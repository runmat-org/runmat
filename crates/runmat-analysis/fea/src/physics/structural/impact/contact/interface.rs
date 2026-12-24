//! Node-to-facet contact and ties between deformable faces.
//!
//! Contact runs in both directions: the nodes of each side against the facets of the other, so
//! neither side is privileged. Each pair of forces is equal and opposite and acts at one
//! point, which conserves momentum. Edges meeting edges between nodes are not detected.
use super::super::model::{ImpactInterface, InterfaceLaw, SurfaceFace};
use super::super::tensor::{add_scaled, dot, norm, scaled, sub};
use super::facets::{corners, facets, interpolate, project, Facet};
use super::search::{candidates, mean_edge, nodal_normals, Owners};
use super::{friction, INTERFACE_SHARE};

/// Search distance as a fraction of the mean facet edge.
const REACH: f64 = 0.5;
/// Largest starting gap that a tie closes over, as a fraction of the mean facet edge.
const TIE_REACH: f64 = 0.1;
/// Nodes per parallel task.
const TASK_NODES: usize = 128;

#[derive(Clone, Copy, Default)]
struct NodeState {
    /// Penalty stiffness while in contact, zero otherwise.
    stiffness: f64,
    facet: u32,
    traction: [f64; 3],
    /// Overlap present in the mesh before the first step; it carries no force.
    overlap: f64,
}

/// Force on one node and its reaction on a facet.
#[derive(Clone, Copy)]
struct Hit {
    node: u32,
    facet: u32,
    weights: [f64; 3],
    force: [f64; 3],
    normal_force: f64,
}

struct Task {
    /// Index into the side's node list, with that node's candidates.
    nodes: Vec<(u32, Vec<u32>)>,
    states: Vec<NodeState>,
    hits: Vec<Hit>,
    stored: f64,
    dissipated: f64,
}

/// One direction of an interface.
struct Side {
    interface: usize,
    /// Force on these nodes counts toward the primary side with this sign.
    sign: f64,
    friction: f64,
    nodes: Vec<u32>,
    /// Facets of the nodes' own side, for their normals.
    own: Vec<Facet>,
    owners: Option<Owners>,
    facets: Vec<Facet>,
    reach: f64,
    states: Vec<NodeState>,
    tasks: Vec<Task>,
}

struct TiedNode {
    node: u32,
    facet: Facet,
    weights: [f64; 3],
    gap: f64,
    stiffness: f64,
}

impl TiedNode {
    /// Force that draws the node back to its place on the facet. Zero on a collapsed facet.
    fn pull(&self, x: &[[f64; 3]]) -> [f64; 3] {
        let at = x[self.node as usize];
        let t = corners(&self.facet, x);
        project(at, &t).map_or([0.0; 3], |found| {
            let anchor = add_scaled(interpolate(&self.weights, &t), self.gap, found.normal);
            scaled(sub(anchor, at), self.stiffness)
        })
    }
}

struct Tie {
    interface: usize,
    sign: f64,
    nodes: Vec<TiedNode>,
}

/// Every deformable interface of a run.
pub(in super::super) struct Interfaces {
    count: usize,
    sides: Vec<Side>,
    ties: Vec<Tie>,
    /// Springs that can act on each node at once; they share the node's mass.
    load: Vec<f64>,
    /// Every node an interface can act on, ascending.
    members: Vec<u32>,
    /// Motion since the last search, compared with half the smallest reach.
    travelled: f64,
    pub searches: u64,
}

/// Positions and velocities of all nodes, and the step that led to them.
#[derive(Clone, Copy)]
pub(in super::super) struct Motion<'a> {
    pub x: &'a [[f64; 3]],
    pub v: &'a [[f64; 3]],
    pub dt: f64,
}

/// Sums of one evaluation.
#[derive(Default)]
pub(in super::super) struct InterfaceOutcome {
    pub stored: f64,
    pub dissipated: f64,
    pub force: Vec<[f64; 3]>,
}

fn facet_nodes(facets: &[Facet]) -> impl Iterator<Item = u32> + '_ {
    facets.iter().flat_map(|facet| facet.nodes)
}

fn surface_nodes(faces: &[SurfaceFace]) -> Vec<u32> {
    let mut nodes: Vec<u32> = faces
        .iter()
        .flat_map(|face| face.nodes.iter().copied())
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

impl Side {
    fn new(
        interface: usize,
        sign: f64,
        friction: f64,
        own: &[SurfaceFace],
        other: &[SurfaceFace],
    ) -> Self {
        let nodes = surface_nodes(own);
        Self {
            interface,
            sign,
            friction,
            states: vec![NodeState::default(); nodes.len()],
            nodes,
            own: facets(own),
            owners: None,
            facets: facets(other),
            reach: 0.0,
            tasks: Vec::new(),
        }
    }

    fn all_bodies(
        interface: usize,
        friction: f64,
        faces: &[SurfaceFace],
        bonded: &[[u32; 2]],
    ) -> Self {
        let (nodes, owners) = Owners::new(faces, bonded);
        Self {
            sign: 0.0,
            states: vec![NodeState::default(); nodes.len()],
            nodes,
            owners: Some(owners),
            ..Self::new(interface, 0.0, friction, faces, faces)
        }
    }

    fn collect_states(&mut self) {
        for task in &mut self.tasks {
            for ((slot, _), state) in task.nodes.iter().zip(&task.states) {
                self.states[*slot as usize] = *state;
            }
        }
        self.tasks.clear();
    }

    fn search(&mut self, x: &[[f64; 3]], load: &mut [f64], first: bool) {
        self.collect_states();
        let normals = nodal_normals(&self.nodes, &self.own, x);
        let lists = candidates(
            &self.nodes,
            &normals,
            self.owners.as_ref(),
            &self.facets,
            x,
            self.reach,
        );
        let mut active: Vec<(u32, Vec<u32>)> = lists
            .into_iter()
            .enumerate()
            .filter(|(_, list)| !list.is_empty())
            .map(|(slot, list)| (slot as u32, list))
            .collect();
        for (slot, list) in &active {
            let node = self.nodes[*slot as usize];
            load[node as usize] += 1.0;
            if let Some((id, contact)) = nearest(x[node as usize], list, &self.facets, x) {
                for member in self.facets[id as usize].nodes {
                    load[member as usize] += 1.0;
                }
                if first {
                    self.states[*slot as usize].overlap = contact.gap.min(0.0);
                }
            }
        }
        while !active.is_empty() {
            let rest = active.split_off(active.len().min(TASK_NODES));
            let nodes = std::mem::replace(&mut active, rest);
            self.tasks.push(Task {
                states: nodes
                    .iter()
                    .map(|(slot, _)| self.states[*slot as usize])
                    .collect(),
                nodes,
                hits: Vec::new(),
                stored: 0.0,
                dissipated: 0.0,
            });
        }
    }
}

/// Closest candidate whose closest point lies along its normal.
#[inline]
fn nearest(
    p: [f64; 3],
    list: &[u32],
    facets: &[Facet],
    x: &[[f64; 3]],
) -> Option<(u32, super::facets::Projection)> {
    let mut best: Option<(u32, super::facets::Projection)> = None;
    for &id in list {
        let t = corners(&facets[id as usize], x);
        let Some(found) = project(p, &t) else {
            continue;
        };
        // Parts that touch have gaps of rounding size, whose direction means nothing.
        let along_normal = found.gap.abs() >= 0.7 * found.distance
            || found.distance <= 1e-9 * norm(sub(t[1], t[0]));
        if along_normal && best.is_none_or(|(_, held)| found.distance < held.distance) {
            best = Some((id, found));
        }
    }
    best
}

/// Stiffness of a spring between a node and a facet that keeps the step stable when every
/// spring counted in `load` acts at once.
fn stiffness(node: u32, facet: &Facet, mass: &[f64], load: &[f64], step: f64) -> f64 {
    let share = |id: u32| load[id as usize].max(1.0) / mass[id as usize];
    let facet_share = facet.nodes.iter().map(|&id| share(id)).fold(0.0, f64::max);
    INTERFACE_SHARE / (step * step * (share(node) + facet_share))
}

impl Interfaces {
    /// Fails with a message when a tie joins no node.
    pub fn new(
        interfaces: &[ImpactInterface],
        bonded: &[[u32; 2]],
        x: &[[f64; 3]],
        mass: &[f64],
        step: f64,
    ) -> Result<Self, String> {
        let mut sides = Vec::new();
        let mut ties = Vec::new();
        let mut load = vec![0.0; x.len()];
        for (index, interface) in interfaces.iter().enumerate() {
            match interface.law {
                InterfaceLaw::Contact { friction } if interface.secondary.is_empty() => {
                    sides.push(Side::all_bodies(
                        index,
                        friction,
                        &interface.primary,
                        bonded,
                    ));
                }
                InterfaceLaw::Contact { friction } => {
                    let (a, b) = (&interface.primary, &interface.secondary);
                    sides.push(Side::new(index, 1.0, friction, a, b));
                    sides.push(Side::new(index, -1.0, friction, b, a));
                }
                InterfaceLaw::Tied { reach } => {
                    ties.push(tie(index, interface, reach, x, &mut load)?);
                }
            }
        }
        for side in &mut sides {
            side.reach = REACH * mean_edge(&side.facets, x);
            side.search(x, &mut load, true);
        }
        for tie in &mut ties {
            for item in &mut tie.nodes {
                item.stiffness = stiffness(item.node, &item.facet, mass, &load, step);
            }
        }
        let mut members: Vec<u32> = sides
            .iter()
            .flat_map(|side| side.nodes.iter().copied().chain(facet_nodes(&side.facets)))
            .chain(ties.iter().flat_map(|tie| {
                tie.nodes
                    .iter()
                    .flat_map(|item| [item.node].into_iter().chain(item.facet.nodes))
            }))
            .collect();
        members.sort_unstable();
        members.dedup();
        Ok(Self {
            count: interfaces.len(),
            searches: u64::from(!sides.is_empty()),
            sides,
            ties,
            load,
            members,
            travelled: 0.0,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Records the largest motion of any node in a step and searches again when needed.
    pub fn follow(&mut self, x: &[[f64; 3]], motion: f64) {
        if self.sides.is_empty() {
            return;
        }
        self.travelled += motion;
        let reach = self
            .sides
            .iter()
            .map(|side| side.reach)
            .fold(f64::INFINITY, f64::min);
        if 2.0 * self.travelled < 0.9 * reach {
            return;
        }
        let mut load = vec![0.0; x.len()];
        for tie in &self.ties {
            for item in &tie.nodes {
                load[item.node as usize] += 1.0;
                for node in item.facet.nodes {
                    load[node as usize] += 1.0;
                }
            }
        }
        for side in &mut self.sides {
            side.search(x, &mut load, false);
        }
        for (held, new) in self.load.iter_mut().zip(load) {
            *held = held.max(new);
        }
        self.travelled = 0.0;
        self.searches += 1;
    }

    /// Adds interface forces to `totals` and normal force magnitudes to `normal`, clearing the
    /// previous evaluation first.
    pub fn evaluate(
        &mut self,
        motion: Motion,
        mass: &[f64],
        step: f64,
        totals: &mut [[f64; 3]],
        normal: &mut [f64],
    ) -> InterfaceOutcome {
        for &node in &self.members {
            totals[node as usize] = [0.0; 3];
            normal[node as usize] = 0.0;
        }
        let mut out = InterfaceOutcome {
            force: vec![[0.0; 3]; self.count],
            ..Default::default()
        };
        let load = &self.load;
        for side in &mut self.sides {
            let (nodes, facets, coefficient) = (&side.nodes, &side.facets, side.friction);
            runmat_cpu_execution::for_each_mut(&mut side.tasks, |task| {
                task.evaluate(nodes, facets, coefficient, motion, |node, facet| {
                    stiffness(node, facet, mass, load, step)
                });
            });
            for task in &side.tasks {
                out.stored += task.stored;
                out.dissipated += task.dissipated;
                for hit in &task.hits {
                    let facet = &side.facets[hit.facet as usize];
                    apply(hit, facet, totals, normal);
                    out.force[side.interface] =
                        add_scaled(out.force[side.interface], side.sign, hit.force);
                }
            }
        }
        for tie in &self.ties {
            let groups: Vec<&[TiedNode]> = tie.nodes.chunks(TASK_NODES).collect();
            let pulls = runmat_cpu_execution::ordered_map(&groups, |group| {
                let pulls: Vec<[f64; 3]> = group.iter().map(|item| item.pull(motion.x)).collect();
                let stored = group
                    .iter()
                    .zip(&pulls)
                    .map(|(item, pull)| 0.5 * dot(*pull, *pull) / item.stiffness)
                    .sum::<f64>();
                (pulls, stored)
            });
            for (group, (pulls, stored)) in groups.iter().zip(pulls) {
                out.stored += stored;
                for (item, force) in group.iter().zip(pulls) {
                    let hit = Hit {
                        node: item.node,
                        facet: 0,
                        weights: item.weights,
                        force,
                        normal_force: 0.0,
                    };
                    apply(&hit, &item.facet, totals, normal);
                    out.force[tie.interface] =
                        add_scaled(out.force[tie.interface], tie.sign, force);
                }
            }
        }
        out
    }
}

fn apply(hit: &Hit, facet: &Facet, force: &mut [[f64; 3]], normal: &mut [f64]) {
    let mut add = |node: u32, scale: f64| {
        let index = node as usize;
        force[index] = add_scaled(force[index], scale, hit.force);
        normal[index] += scale.abs() * hit.normal_force;
    };
    add(hit.node, 1.0);
    for (node, weight) in facet.nodes.into_iter().zip(hit.weights) {
        if weight != 0.0 {
            add(node, -weight);
        }
    }
}

impl Task {
    fn evaluate(
        &mut self,
        nodes: &[u32],
        facets: &[Facet],
        coefficient: f64,
        motion: Motion,
        stiffness: impl Fn(u32, &Facet) -> f64,
    ) {
        let Motion { x, v, dt } = motion;
        self.hits.clear();
        self.stored = 0.0;
        self.dissipated = 0.0;
        for ((slot, list), state) in self.nodes.iter().zip(&mut self.states) {
            let node = nodes[*slot as usize];
            let found = nearest(x[node as usize], list, facets, x);
            if let Some((_, contact)) = &found {
                state.overlap = state.overlap.max(contact.gap.min(0.0));
            }
            let Some((id, contact)) = found.filter(|(_, c)| c.gap < state.overlap) else {
                if state.stiffness > 0.0 {
                    // Release gives up the energy of the tangential spring.
                    self.dissipated += 0.5 * dot(state.traction, state.traction) / state.stiffness;
                    state.stiffness = 0.0;
                    state.traction = [0.0; 3];
                }
                continue;
            };
            let facet = &facets[id as usize];
            if state.stiffness == 0.0 {
                state.stiffness = stiffness(node, facet);
            } else if state.facet != id {
                // Sliding onto lighter nodes may only soften the spring.
                state.stiffness = state.stiffness.min(stiffness(node, facet));
            }
            state.facet = id;
            let depth = state.overlap - contact.gap;
            let normal_force = state.stiffness * depth;
            let relative = sub(
                v[node as usize],
                interpolate(&contact.weights, &corners(facet, v)),
            );
            let slide = friction(
                state.traction,
                contact.normal,
                scaled(relative, dt),
                state.stiffness,
                coefficient * normal_force,
            );
            state.traction = slide.traction;
            self.stored += 0.5 * normal_force * depth + slide.stored;
            self.dissipated += slide.dissipated;
            self.hits.push(Hit {
                node,
                facet: id,
                weights: contact.weights,
                force: add_scaled(slide.traction, normal_force, contact.normal),
                normal_force,
            });
        }
    }
}

/// Joins the nodes of the finer side to the facets they lie on.
fn tie(
    index: usize,
    interface: &ImpactInterface,
    reach: Option<f64>,
    x: &[[f64; 3]],
    load: &mut [f64],
) -> Result<Tie, String> {
    let primary_nodes = surface_nodes(&interface.primary);
    let secondary_nodes = surface_nodes(&interface.secondary);
    let secondary_finer = secondary_nodes.len() >= primary_nodes.len();
    let (nodes, own, other, sign) = if secondary_finer {
        (
            secondary_nodes,
            &interface.secondary,
            &interface.primary,
            -1.0,
        )
    } else {
        (primary_nodes, &interface.primary, &interface.secondary, 1.0)
    };
    let own = facets(own);
    let other = facets(other);
    let reach = reach.unwrap_or_else(|| TIE_REACH * mean_edge(&other, x));
    let normals = nodal_normals(&nodes, &own, x);
    let lists = candidates(&nodes, &normals, None, &other, x, reach);
    let mut tied = Vec::new();
    for (&node, list) in nodes.iter().zip(&lists) {
        let Some((id, found)) = nearest(x[node as usize], list, &other, x) else {
            continue;
        };
        if found.distance > reach {
            continue;
        }
        let facet = other[id as usize];
        load[node as usize] += 1.0;
        for member in facet.nodes {
            load[member as usize] += 1.0;
        }
        tied.push(TiedNode {
            node,
            facet,
            weights: found.weights,
            gap: found.gap,
            stiffness: 0.0,
        });
    }
    if tied.is_empty() {
        return Err(format!(
            "interface `{}` is tied, but its two sides do not touch",
            interface.name
        ));
    }
    Ok(Tie {
        interface: index,
        sign,
        nodes: tied,
    })
}
