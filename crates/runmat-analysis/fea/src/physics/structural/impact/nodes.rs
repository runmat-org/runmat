//! Nodal state and the passes over it.
use super::block::{slot, slot_force, ElementBlock, BLOCK_ELEMENTS};
use super::contact::FLOOR_SHARE;
use super::model::{HeldNode, RigidFloor};
use super::tensor::{add_scaled, dot, scaled, sub};

const TASK_NODES: usize = 1024;

/// Element-node entries that act on each node.
pub(super) struct Gather {
    start: Vec<u32>,
    slots: Vec<u32>,
}

impl Gather {
    pub fn new(blocks: &[ElementBlock], stride: usize, nodes: usize) -> Self {
        let mut start = vec![0u32; nodes + 1];
        let each = |visit: &mut dyn FnMut(u32, u32)| {
            for (index, block) in blocks.iter().enumerate() {
                for local in 0..block.len() {
                    for (entry, &node) in block.element_nodes(local).iter().enumerate() {
                        visit(node, slot(index * BLOCK_ELEMENTS + local, stride, entry));
                    }
                }
            }
        };
        each(&mut |node, _| start[node as usize + 1] += 1);
        for node in 0..nodes {
            start[node + 1] += start[node];
        }
        let mut next = start.clone();
        let mut slots = vec![0; start[nodes] as usize];
        each(&mut |node, slot| {
            slots[next[node as usize] as usize] = slot;
            next[node as usize] += 1;
        });
        Self { start, slots }
    }

    #[inline(always)]
    fn sum(&self, node: usize, blocks: &[ElementBlock]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for &slot in &self.slots[self.start[node] as usize..self.start[node + 1] as usize] {
            out = add_scaled(out, 1.0, slot_force(blocks, slot));
        }
        out
    }
}

/// Nodal arrays in solver order.
pub(super) struct Nodes {
    pub x: Vec<[f64; 3]>,
    pub start: Vec<[f64; 3]>,
    /// Velocity at the half step before the current time.
    pub v: Vec<[f64; 3]>,
    pub a: Vec<[f64; 3]>,
    pub mass: Vec<f64>,
    /// Mass-proportional damping rate, 1/s.
    pub damping: Vec<f64>,
    held: Vec<[bool; 3]>,
    exterior: Vec<bool>,
    /// Friction force of the floor on each node.
    floor_tangent: Vec<[f64; 3]>,
    /// Current normal force of the floor.
    floor_normal: Vec<f64>,
    /// Interface forces and their normal magnitudes.
    pub interface_force: Vec<[f64; 3]>,
    pub interface_normal: Vec<f64>,
    /// Time integral of the normal contact force since the last output.
    pub normal_impulse: Vec<f64>,
    /// Force of the floor and of held directions on each node, and its time integral since the
    /// last output.
    support: Vec<[f64; 3]>,
    pub support_impulse: Vec<[f64; 3]>,
}

/// Sums of a node pass.
#[derive(Clone, Copy, Default)]
pub(super) struct NodeSums {
    pub floor_force: [f64; 3],
    pub contact_stored: f64,
    pub friction: f64,
    pub damping: f64,
    pub fastest_squared: f64,
}

struct AssembleTask<'a> {
    a: &'a mut [[f64; 3]],
    tangent: &'a mut [[f64; 3]],
    normal: &'a mut [f64],
    impulse: &'a mut [f64],
    support: &'a mut [[f64; 3]],
    support_impulse: &'a mut [[f64; 3]],
    sums: NodeSums,
}

struct AdvanceTask<'a> {
    x: &'a mut [[f64; 3]],
    v: &'a mut [[f64; 3]],
    impulse: &'a mut [f64],
    support_impulse: &'a mut [[f64; 3]],
    sums: NodeSums,
}

impl Nodes {
    pub fn new(
        x: Vec<[f64; 3]>,
        mut v: Vec<[f64; 3]>,
        mass: Vec<f64>,
        damping: Vec<f64>,
        held: &[HeldNode],
        exterior: Vec<bool>,
    ) -> Self {
        let count = x.len();
        let mut fixed = vec![[false; 3]; count];
        for item in held {
            for axis in 0..3 {
                fixed[item.node as usize][axis] |= item.axes[axis];
            }
        }
        for (v, fixed) in v.iter_mut().zip(&fixed) {
            for axis in 0..3 {
                if fixed[axis] {
                    v[axis] = 0.0;
                }
            }
        }
        Self {
            start: x.clone(),
            x,
            v,
            a: vec![[0.0; 3]; count],
            mass,
            damping,
            held: fixed,
            exterior,
            floor_tangent: vec![[0.0; 3]; count],
            floor_normal: vec![0.0; count],
            interface_force: vec![[0.0; 3]; count],
            interface_normal: vec![0.0; count],
            normal_impulse: vec![0.0; count],
            support: vec![[0.0; 3]; count],
            support_impulse: vec![[0.0; 3]; count],
        }
    }

    /// Accelerations at the current positions. `dt` is the step that led here and `reference`
    /// the step from which contact stiffness is taken.
    pub fn assemble(
        &mut self,
        gather: &Gather,
        blocks: &[ElementBlock],
        gravity: [f64; 3],
        floor: Option<&RigidFloor>,
        dt: f64,
        reference: f64,
    ) -> NodeSums {
        let mut tasks: Vec<AssembleTask> = self
            .a
            .chunks_mut(TASK_NODES)
            .zip(self.floor_tangent.chunks_mut(TASK_NODES))
            .zip(self.floor_normal.chunks_mut(TASK_NODES))
            .zip(self.normal_impulse.chunks_mut(TASK_NODES))
            .zip(self.support.chunks_mut(TASK_NODES))
            .zip(self.support_impulse.chunks_mut(TASK_NODES))
            .map(
                |(((((a, tangent), normal), impulse), support), support_impulse)| AssembleTask {
                    a,
                    tangent,
                    normal,
                    impulse,
                    support,
                    support_impulse,
                    sums: NodeSums::default(),
                },
            )
            .collect();
        let (x, v, mass, held, exterior) =
            (&self.x, &self.v, &self.mass, &self.held, &self.exterior);
        let (interface, interface_normal) = (&self.interface_force, &self.interface_normal);
        runmat_cpu_execution::for_each_mut_indexed(&mut tasks, |task, work| {
            for local in 0..work.a.len() {
                let node = task * TASK_NODES + local;
                let mut force = sub(interface[node], gather.sum(node, blocks));
                work.normal[local] = 0.0;
                let mut support = [0.0; 3];
                if let Some(floor) = floor.filter(|_| exterior[node]) {
                    let stiffness = FLOOR_SHARE * mass[node] / (reference * reference);
                    if let Some(hit) = floor.contact(
                        x[node],
                        scaled(v[node], dt),
                        stiffness,
                        &mut work.tangent[local],
                    ) {
                        force = add_scaled(force, 1.0, hit.force);
                        support = hit.force;
                        work.normal[local] = hit.normal_force;
                        work.sums.floor_force = add_scaled(work.sums.floor_force, 1.0, hit.force);
                        work.sums.contact_stored += hit.stored;
                        work.sums.friction += hit.dissipated;
                    }
                }
                work.impulse[local] += 0.5 * dt * (work.normal[local] + interface_normal[node]);
                let inverse = mass[node].recip();
                for axis in 0..3 {
                    work.a[local][axis] = if held[node][axis] {
                        support[axis] -= force[axis] + mass[node] * gravity[axis];
                        0.0
                    } else {
                        gravity[axis] + force[axis] * inverse
                    };
                }
                work.support[local] = support;
                work.support_impulse[local] =
                    add_scaled(work.support_impulse[local], 0.5 * dt, support);
            }
        });
        reduce(tasks.iter().map(|task| task.sums))
    }

    /// Velocity and position update: `before` is the step that led here, `dt` the next one.
    /// `drift` is the common velocity left out of the speed used by the contact search.
    pub fn advance(&mut self, before: f64, dt: f64, drift: [f64; 3]) -> NodeSums {
        let mut tasks: Vec<AdvanceTask> = self
            .x
            .chunks_mut(TASK_NODES)
            .zip(self.v.chunks_mut(TASK_NODES))
            .zip(self.normal_impulse.chunks_mut(TASK_NODES))
            .zip(self.support_impulse.chunks_mut(TASK_NODES))
            .map(|(((x, v), impulse), support_impulse)| AdvanceTask {
                x,
                v,
                impulse,
                support_impulse,
                sums: NodeSums::default(),
            })
            .collect();
        let kick = 0.5 * (before + dt);
        let (a, mass, damping) = (&self.a, &self.mass, &self.damping);
        let (floor, interface) = (&self.floor_normal, &self.interface_normal);
        let support = &self.support;
        runmat_cpu_execution::for_each_mut_indexed(&mut tasks, |task, work| {
            for local in 0..work.x.len() {
                let node = task * TASK_NODES + local;
                work.impulse[local] += 0.5 * dt * (floor[node] + interface[node]);
                work.support_impulse[local] =
                    add_scaled(work.support_impulse[local], 0.5 * dt, support[node]);
                let old = work.v[local];
                let mut new = add_scaled(old, kick, a[node]);
                if damping[node] > 0.0 {
                    let half = 0.5 * damping[node] * kick;
                    for axis in 0..3 {
                        new[axis] =
                            ((1.0 - half) * old[axis] + kick * a[node][axis]) / (1.0 + half);
                    }
                    let middle = scaled(add_scaled(old, 1.0, new), 0.5);
                    work.sums.damping += mass[node] * damping[node] * kick * dot(middle, middle);
                }
                work.v[local] = new;
                work.x[local] = add_scaled(work.x[local], dt, new);
                let relative = sub(new, drift);
                work.sums.fastest_squared = work.sums.fastest_squared.max(dot(relative, relative));
            }
        });
        reduce(tasks.iter().map(|task| task.sums))
    }

    /// Velocity at the current time, half a step past the stored velocity.
    pub fn velocity(&self, node: usize, dt: f64) -> [f64; 3] {
        add_scaled(self.v[node], 0.5 * dt, self.a[node])
    }

    /// Kinetic energy as the product of the half-step velocities on both sides of the current
    /// time. Central differences conserve this form exactly in a linear system.
    pub fn kinetic(&self, dt: f64) -> f64 {
        (0..self.x.len())
            .map(|node| {
                let after = add_scaled(self.v[node], dt, self.a[node]);
                0.5 * self.mass[node] * dot(self.v[node], after)
            })
            .sum()
    }

    /// Work of gravity since the start.
    pub fn gravity_work(&self, gravity: [f64; 3]) -> f64 {
        (0..self.x.len())
            .map(|node| self.mass[node] * dot(gravity, sub(self.x[node], self.start[node])))
            .sum()
    }
}

fn reduce(parts: impl Iterator<Item = NodeSums>) -> NodeSums {
    parts.fold(NodeSums::default(), |a, b| NodeSums {
        floor_force: add_scaled(a.floor_force, 1.0, b.floor_force),
        contact_stored: a.contact_stored + b.contact_stored,
        friction: a.friction + b.friction,
        damping: a.damping + b.damping,
        fastest_squared: a.fastest_squared.max(b.fastest_squared),
    })
}
