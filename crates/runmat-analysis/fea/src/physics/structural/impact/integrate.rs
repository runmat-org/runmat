//! Central-difference time integration and outputs.
//!
//! Velocities live at half steps. With accelerations `a_n` at time `t_n`:
//! `v_(n+1/2) = v_(n-1/2) + (dt_(n-1) + dt_n) / 2 a_n` and `x_(n+1) = x_n + dt_n v_(n+1/2)`.
use super::block::{BlockOutcome, ElementBlock, BLOCK_ELEMENTS};
use super::contact::interface::{InterfaceOutcome, Interfaces, Motion};
use super::layout::Layout;
use super::material::ImpactMaterial;
use super::model::{
    EnergyBalance, HeldNode, ImpactControls, ImpactElements, ImpactError, ImpactHistoryPoint,
    ImpactInterface, ImpactModel, ImpactSnapshot, ImpactSummary, RigidFloor,
};
use super::nodal_volume::NodalVolumes;
use super::nodes::{Gather, NodeSums, Nodes};
use super::surface::SurfacePressure;
use super::tensor::{add_scaled, scaled, sub};

/// Energy residual, as a fraction of the energy put in, above which a run fails.
const ENERGY_LIMIT: f64 = 0.05;
/// Steps between progress reports. A host limits how often it shows them; on a large mesh a longer
/// interval leaves whole seconds without one.
const PROGRESS_STEPS: u64 = 50;

/// Receives results while the solver runs.
pub trait ImpactObserver {
    /// Checked every step; `true` stops the run.
    fn cancelled(&self) -> bool {
        false
    }
    /// Simulated time reached, steps taken and the current step.
    fn progress(&mut self, _time: f64, _steps: u64, _step: f64) {}
    /// Called at time zero and at the end of every output interval.
    fn snapshot(&mut self, snapshot: ImpactSnapshot);
}

struct Run {
    layout: Layout,
    materials: Vec<ImpactMaterial>,
    blocks: Vec<ElementBlock>,
    volumes: Option<NodalVolumes>,
    gather: Gather,
    nodes: Nodes,
    interfaces: Interfaces,
    floor: Option<RigidFloor>,
    gravity: [f64; 3],
    surface: SurfacePressure,
    body_mass: Vec<f64>,
    added_mass: f64,
    /// Step from which contact stiffness is taken; no later step exceeds it.
    reference_step: f64,
    stable_step: f64,
    viscous: f64,
    damping: f64,
    friction: f64,
    contact_stored: f64,
    floor_force: [f64; 3],
    interface_force: Vec<[f64; 3]>,
    floor_impulse: [f64; 3],
    interface_impulse: Vec<[f64; 3]>,
}

/// Runs the model to its end time, using the CPU pool of the calling thread.
pub fn solve(
    model: &ImpactModel,
    controls: &ImpactControls,
    observer: &mut dyn ImpactObserver,
) -> Result<ImpactSummary, ImpactError> {
    validate(model, controls)?;
    let mut run = Run::new(model, controls)?;
    let mut summary = ImpactSummary {
        total_mass: run.nodes.mass.iter().sum::<f64>() - run.added_mass,
        added_mass: run.added_mass,
        body_mass: run.body_mass.clone(),
        ..Default::default()
    };
    run.forces(0.0, 0.0)?;
    summary.first_step = run.stable_step.min(run.reference_step);
    summary.smallest_step = f64::INFINITY;

    let initial_kinetic = run.nodes.kinetic(0.0);
    let mut largest_input = initial_kinetic;
    let mut worst_residual: f64 = 0.0;
    let mut momentum = run.body_momentum(0.0);
    let mut velocity: Vec<[f64; 3]> = run.nodes.v.clone();
    observer.snapshot(run.snapshot(0.0, 0.0, initial_kinetic, None, &momentum, &velocity));

    let interval = controls.end_time / controls.output_intervals as f64;
    let (mut time, mut before) = (0.0, 0.0);
    for output in 1..=controls.output_intervals {
        let end = interval * output as f64;
        while time < end {
            if observer.cancelled() {
                return Err(ImpactError::Cancelled);
            }
            let remaining = end - time;
            let count = (remaining / run.stable_step.min(run.reference_step))
                .ceil()
                .max(1.0);
            let dt = remaining / count;
            run.step(before, dt, time)?;
            time = if count == 1.0 { end } else { time + dt };
            before = dt;
            summary.steps += 1;
            summary.smallest_step = summary.smallest_step.min(dt);
            if summary.steps.is_multiple_of(PROGRESS_STEPS) {
                observer.progress(time, summary.steps, dt);
            }
        }
        let new_momentum = run.body_momentum(before);
        let new_velocity: Vec<[f64; 3]> = (0..run.nodes.x.len())
            .map(|node| run.nodes.velocity(node, before))
            .collect();
        let snapshot = run.snapshot(
            time,
            before,
            initial_kinetic,
            Some(interval),
            &momentum,
            &velocity,
        );
        momentum = new_momentum;
        velocity = new_velocity;
        let energy = snapshot.history.energy;
        largest_input = largest_input
            .max(initial_kinetic + energy.external)
            .max(energy.elastic);
        worst_residual = worst_residual.max(energy.residual.abs());
        summary.energy_error = worst_residual / largest_input.max(f64::MIN_POSITIVE);
        observer.snapshot(snapshot);
        observer.progress(time, summary.steps, before);
        if summary.energy_error > ENERGY_LIMIT {
            return Err(ImpactError::EnergyBalance {
                percent: 100.0 * summary.energy_error,
                time,
            });
        }
    }
    summary.contact_searches = run.interfaces.searches;
    Ok(summary)
}

fn validate(model: &ImpactModel, controls: &ImpactControls) -> Result<(), ImpactError> {
    let fail = |message: &str| Err(ImpactError::Model(message.into()));
    let nodes = model.coordinates.len();
    if model.elements.is_empty() || nodes == 0 {
        return fail("the mesh is empty");
    }
    if model.elements.len() > u32::MAX as usize / 16 || nodes > u32::MAX as usize {
        return fail("the mesh has too many elements to index");
    }
    if model.element_material.len() != model.elements.len()
        || model.element_body.len() != model.elements.len()
        || model.initial_velocity.len() != nodes
    {
        return fail("element or node data do not match the mesh");
    }
    if !(controls.end_time > 0.0 && controls.end_time.is_finite()) || controls.output_intervals == 0
    {
        return fail("the duration and the number of outputs must be positive");
    }
    if !(0.0..=1.0).contains(&controls.added_mass_limit) {
        return fail("the added mass limit must lie between 0 and 1");
    }
    for material in &model.materials {
        if !(material.density > 0.0 && material.bulk > 0.0 && material.shear > 0.0) {
            return fail("every material needs positive density and stiffness");
        }
        if !(material.mass_damping >= 0.0 && material.stiffness_damping >= 0.0) {
            return fail("damping coefficients cannot be negative");
        }
    }
    if model
        .element_material
        .iter()
        .any(|&m| m as usize >= model.materials.len())
        || model
            .element_body
            .iter()
            .any(|&b| b as usize >= model.body_count)
    {
        return fail("an element names a material or body that does not exist");
    }
    let inside = |node: &u32| (*node as usize) < nodes;
    let connected = match &model.elements {
        ImpactElements::Linear(list) => list.iter().flatten().all(inside),
        ImpactElements::Quadratic(list) => list.iter().flatten().all(inside),
    };
    let faces = model.exterior.iter().chain(
        model
            .interfaces
            .iter()
            .flat_map(|i| i.primary.iter().chain(&i.secondary)),
    );
    if !connected
        || !model.held.iter().all(|held| inside(&held.node))
        || !faces
            .into_iter()
            .all(|face| matches!(face.nodes.len(), 3 | 6) && face.nodes.iter().all(inside))
    {
        return fail("the mesh refers to a node that does not exist");
    }
    Ok(())
}

impl Run {
    fn new(model: &ImpactModel, controls: &ImpactControls) -> Result<Self, ImpactError> {
        let layout = Layout::new(model);
        let elements = layout.elements(&model.elements);
        let element_material = layout.by_element(&model.element_material);
        let element_body = layout.by_element(&model.element_body);
        let x = layout.by_node(&model.coordinates);
        let materials = model.materials.clone();

        let ranges: Vec<std::ops::Range<usize>> = (0..elements.len())
            .step_by(BLOCK_ELEMENTS)
            .map(|start| start..(start + BLOCK_ELEMENTS).min(elements.len()))
            .collect();
        let mut blocks = runmat_cpu_execution::ordered_map(&ranges, |range| {
            ElementBlock::new(
                range.start,
                &elements,
                range.clone(),
                &element_material,
                &element_body,
                &materials,
                &x,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>, usize>>()
        .map_err(|element| {
            ImpactError::Model(format!(
                "element {} has no positive volume",
                layout.element[element]
            ))
        })?;
        let added_mass =
            super::scaling::add_mass(&mut blocks, &materials, controls.added_mass_limit);

        let mut mass = vec![0.0; x.len()];
        let mut damping = vec![0.0; x.len()];
        let mut body_mass = vec![0.0; model.body_count];
        let mut element = 0;
        for block in &blocks {
            for local in 0..block.len() {
                let rate = materials[element_material[element] as usize].mass_damping;
                body_mass[block.body[local] as usize] += block.mass[local];
                for (entry, &node) in block.element_nodes(local).iter().enumerate() {
                    let share = block.nodal_mass(local, entry);
                    mass[node as usize] += share;
                    damping[node as usize] += rate * share;
                }
                element += 1;
            }
        }
        for (rate, mass) in damping.iter_mut().zip(&mass) {
            *rate /= mass;
        }
        if mass.iter().any(|&mass| mass <= 0.0) {
            return Err(ImpactError::Model("a node belongs to no element".into()));
        }

        let exterior_faces = layout.faces(&model.exterior);
        let mut exterior = vec![false; x.len()];
        for node in exterior_faces.iter().flat_map(|face| &face.nodes) {
            exterior[*node as usize] = true;
        }
        let held: Vec<HeldNode> = model
            .held
            .iter()
            .map(|held| HeldNode {
                node: layout.position[held.node as usize],
                axes: held.axes,
            })
            .collect();
        let stride = match &elements {
            ImpactElements::Linear(_) => 4,
            ImpactElements::Quadratic(_) => 10,
        };
        let gather = Gather::new(&blocks, stride, x.len());
        let volumes = match &elements {
            ImpactElements::Linear(list) => Some(NodalVolumes::new(
                list,
                &element_material,
                &element_body,
                &materials,
                &blocks,
                &x,
            )),
            ImpactElements::Quadratic(_) => None,
        };
        let reference_step = blocks
            .iter()
            .flat_map(|block| (0..block.len()).map(|local| block.element_step(local, &materials)))
            .fold(f64::INFINITY, f64::min);
        let interfaces: Vec<ImpactInterface> = model
            .interfaces
            .iter()
            .map(|interface| ImpactInterface {
                name: interface.name.clone(),
                law: interface.law,
                primary: layout.faces(&interface.primary),
                secondary: layout.faces(&interface.secondary),
            })
            .collect();
        let interface_count = interfaces.len();
        let interfaces = Interfaces::new(&interfaces, &model.bonded, &x, &mass, reference_step)
            .map_err(ImpactError::Model)?;
        let v = layout.by_node(&model.initial_velocity);
        Ok(Self {
            surface: SurfacePressure::new(&exterior_faces, &x),
            nodes: Nodes::new(x, v, mass, damping, &held, exterior),
            layout,
            materials,
            blocks,
            volumes,
            gather,
            interfaces,
            floor: model.floor,
            gravity: model.gravity,
            body_mass,
            added_mass,
            reference_step,
            stable_step: reference_step,
            viscous: 0.0,
            damping: 0.0,
            friction: 0.0,
            contact_stored: 0.0,
            floor_force: [0.0; 3],
            interface_force: vec![[0.0; 3]; interface_count],
            floor_impulse: [0.0; 3],
            interface_impulse: vec![[0.0; 3]; interface_count],
        })
    }

    /// Advances to the next time and evaluates forces there.
    fn step(&mut self, before: f64, dt: f64, time: f64) -> Result<(), ImpactError> {
        self.accumulate(0.5 * dt);
        let drift = if self.interfaces.is_empty() {
            [0.0; 3]
        } else {
            self.nodes.v[0]
        };
        let sums = self.nodes.advance(before, dt, drift);
        self.damping += sums.damping;
        if !self.interfaces.is_empty() {
            self.interfaces
                .follow(&self.nodes.x, sums.fastest_squared.sqrt() * dt);
        }
        self.forces(dt, time + dt)?;
        self.accumulate(0.5 * dt);
        Ok(())
    }

    fn accumulate(&mut self, dt: f64) {
        self.floor_impulse = add_scaled(self.floor_impulse, dt, self.floor_force);
        for (sum, force) in self.interface_impulse.iter_mut().zip(&self.interface_force) {
            *sum = add_scaled(*sum, dt, *force);
        }
    }

    fn forces(&mut self, dt: f64, time: f64) -> Result<(), ImpactError> {
        if let Some(volumes) = &mut self.volumes {
            volumes.update(&self.blocks, &self.nodes.x);
        }
        let (nodes, materials, volumes) = (&self.nodes, &self.materials, &self.volumes);
        let pressure = |element: usize| volumes.as_ref().map_or(0.0, |v| v.pressure(element));
        let mut tasks: Vec<(&mut ElementBlock, Option<BlockOutcome>)> =
            self.blocks.iter_mut().map(|block| (block, None)).collect();
        runmat_cpu_execution::for_each_mut(&mut tasks, |(block, outcome)| {
            *outcome = Some(block.internal_forces(&nodes.x, &nodes.v, materials, pressure, dt));
        });
        let mut stable = f64::INFINITY;
        for outcome in tasks.into_iter().filter_map(|(_, outcome)| outcome) {
            if let Some(element) = outcome.inverted {
                return Err(ImpactError::Inverted {
                    element: self.layout.element[element] as usize,
                    time,
                });
            }
            self.viscous += outcome.viscous_work;
            stable = stable.min(outcome.stable_step);
        }
        if !(stable.is_finite() && stable > 0.0) {
            return Err(ImpactError::Model(format!(
                "the stable step is not finite at {time:.4e} s"
            )));
        }
        self.stable_step = stable;
        let InterfaceOutcome {
            stored,
            dissipated,
            force,
        } = if self.interfaces.is_empty() {
            InterfaceOutcome::default()
        } else {
            self.interfaces.evaluate(
                Motion {
                    x: &self.nodes.x,
                    v: &self.nodes.v,
                    dt,
                },
                &self.nodes.mass,
                self.reference_step,
                &mut self.nodes.interface_force,
                &mut self.nodes.interface_normal,
            )
        };
        self.interface_force = force;
        let sums: NodeSums = self.nodes.assemble(
            &self.gather,
            &self.blocks,
            self.gravity,
            self.floor.as_ref(),
            dt,
            self.reference_step,
        );
        self.floor_force = sums.floor_force;
        self.friction += sums.friction + dissipated;
        self.contact_stored = sums.contact_stored + stored;
        Ok(())
    }

    fn body_momentum(&self, before: f64) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0; 3]; self.body_mass.len()];
        for block in &self.blocks {
            for local in 0..block.len() {
                let sum = &mut out[block.body[local] as usize];
                for (entry, &node) in block.element_nodes(local).iter().enumerate() {
                    *sum = add_scaled(
                        *sum,
                        block.nodal_mass(local, entry),
                        self.nodes.velocity(node as usize, before),
                    );
                }
            }
        }
        out
    }

    /// Fields and histories at the current time. `interval` is the time since the last output,
    /// when `momentum` and `velocity` were taken; `None` at the start.
    fn snapshot(
        &mut self,
        time: f64,
        before: f64,
        initial_kinetic: f64,
        interval: Option<f64>,
        momentum: &[[f64; 3]],
        velocity: &[[f64; 3]],
    ) -> ImpactSnapshot {
        let rate = interval.map_or(0.0, f64::recip);
        let (nodes, materials, volumes) = (&self.nodes, &self.materials, &self.volumes);
        let indexed: Vec<(usize, &ElementBlock)> = self.blocks.iter().enumerate().collect();
        let recovered = runmat_cpu_execution::ordered_map(&indexed, |(index, block)| {
            (0..block.len())
                .map(|local| {
                    let pressure = volumes
                        .as_ref()
                        .map_or(0.0, |v| v.pressure(index * BLOCK_ELEMENTS + local));
                    block.recover(local, &nodes.x, materials, pressure)
                })
                .collect::<Vec<_>>()
        });
        let (mut stress, mut strain, mut plastic_strain) = (Vec::new(), Vec::new(), Vec::new());
        let mut elastic = volumes.as_ref().map_or(0.0, NodalVolumes::energy);
        let mut plastic = 0.0;
        for element in recovered.iter().flatten() {
            stress.push(element.stress);
            strain.push(element.strain);
            plastic_strain.push(element.plastic_strain);
            elastic += element.elastic_energy;
            plastic += element.plastic_work;
        }
        let kinetic = nodes.kinetic(before);
        let external = nodes.gravity_work(self.gravity);
        let residual = kinetic
            + elastic
            + plastic
            + self.viscous
            + self.damping
            + self.contact_stored
            + self.friction
            - external
            - initial_kinetic;
        let now = self.body_momentum(before);
        let body_force: Vec<[f64; 3]> = now
            .iter()
            .zip(momentum)
            .map(|(now, then)| scaled(sub(*now, *then), rate))
            .collect();
        let count = nodes.x.len();
        let current: Vec<[f64; 3]> = (0..count).map(|n| nodes.velocity(n, before)).collect();
        let acceleration: Vec<[f64; 3]> = current
            .iter()
            .zip(velocity)
            .map(|(now, then)| scaled(sub(*now, *then), rate))
            .collect();
        let displacement: Vec<[f64; 3]> = nodes
            .x
            .iter()
            .zip(&nodes.start)
            .map(|(x, start)| sub(*x, *start))
            .collect();
        let mean_force: Vec<f64> = nodes.normal_impulse.iter().map(|i| i * rate).collect();
        let pressure = self.surface.pressure(&mean_force);
        let support: Vec<[f64; 3]> = nodes
            .support_impulse
            .iter()
            .map(|impulse| scaled(*impulse, rate))
            .collect();
        let (by_node, by_element) = (&self.layout.node, &self.layout.element);
        let snapshot = ImpactSnapshot {
            time,
            displacement: Layout::restore(by_node, &displacement),
            velocity: Layout::restore(by_node, &current),
            acceleration: Layout::restore(by_node, &acceleration),
            support_force: Layout::restore(by_node, &support),
            contact_pressure: Layout::restore(by_node, &pressure),
            stress: Layout::restore(by_element, &stress),
            strain: Layout::restore(by_element, &strain),
            plastic_strain: Layout::restore(by_element, &plastic_strain),
            history: ImpactHistoryPoint {
                time,
                energy: EnergyBalance {
                    kinetic,
                    elastic,
                    plastic,
                    viscous: self.viscous,
                    damping: self.damping,
                    contact: self.contact_stored,
                    friction: self.friction,
                    external,
                    residual,
                },
                floor_force: scaled(self.floor_impulse, rate),
                interface_force: self
                    .interface_impulse
                    .iter()
                    .map(|impulse| scaled(*impulse, rate))
                    .collect(),
                body_acceleration: body_force
                    .iter()
                    .zip(&self.body_mass)
                    .map(|(force, mass)| scaled(*force, mass.recip()))
                    .collect(),
                body_force,
                momentum: now
                    .iter()
                    .fold([0.0; 3], |sum, body| add_scaled(sum, 1.0, *body)),
            },
        };
        self.nodes.normal_impulse.fill(0.0);
        self.nodes.support_impulse.fill([0.0; 3]);
        self.floor_impulse = [0.0; 3];
        self.interface_impulse.fill([0.0; 3]);
        snapshot
    }
}
