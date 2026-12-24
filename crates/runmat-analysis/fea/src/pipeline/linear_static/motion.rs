//! Two warnings about the movement a linear static study reports.
//!
//! A linear study solves for any support stiffness and any load size, so it also returns an
//! answer when a part is held by almost nothing, or when the movement is too large for the
//! small-movement equations. Both warnings are statements about the movement: they change no
//! result, status or verdict.
//!
//! **A part moves as a block** ([`BLOCK_MOTION_CODE`]). For each solid part, the motion is split
//! into the best rigid motion (a volume-weighted least-squares fit) and the rest, which is the
//! part's own change of shape. The part is named when all three hold:
//!
//! - the rigid motion is at least [`BLOCK_RATIO`] times the change of shape (root mean square);
//! - the rigid motion reaches [`BLOCK_MOVEMENT`] of the model's size, the diagonal of its
//!   bounding box;
//! - something soft holds the part: a spring or foundation on the part itself, or another part
//!   of which half the volume is strained by [`SOFT_STRAIN`] or more. A stiff part carried by a
//!   bending arm also moves as a block, but it is well supported, so it is not named.
//!
//! A part whose displacement the study prescribes is never named. Working mounts stay below the
//! movement limit: machine feet, a pump on isolators, a foam pad, a footing on loose soil and a
//! gel camera damper reach 0.1 to 1.2 % of the model's size with ratios from 180 to 150 000. The
//! ratio alone therefore cannot tell a mount from a missing support. A thin, very soft pad that
//! moves less than the limit stays silent.
//!
//! **The movement is large** ([`LARGE_MOVEMENT_CODE`]). More than [`TAIL_SHARE`] of a part's
//! volume turns by [`LARGE_ROTATION_RAD`] or is strained by [`LARGE_STRAIN`]; for shells and
//! beams, more than that share of the nodes turn by that angle. For a cantilever with a dead tip
//! load, the exact large-deflection solution puts the linear tip deflection 4 % too high and the
//! root moment 2 % too high at a tip slope of 0.3 rad, and 22 % too high at 0.75 rad.
//! The rule misses a thin panel held on all its edges: stretching stiffens it when the deflection
//! nears its thickness, while its slopes are still small.
//!
//! The two never describe one cause: a part named as a block, and the soft part that holds it,
//! do not count as large movement. The block text then says that the movement is also too large.

use std::collections::{HashMap, HashSet};

use runmat_analysis_core::{AnalysisModel, PropertyRegionScope, PropertyRegionTarget};
use runmat_geometry_core::PersistentEntityId;
use runmat_meshing_core::SolverMeshArtifact;
use runmat_types::physical::result_text::format_significant;

use crate::{
    assembly::{dofs::StructuralDofKind, AssemblySummary, SolidRecoveryGeometry},
    connectors::{CanonicalConnectorEntry, CanonicalStructuralConnectorPlan},
    constraints::CanonicalStructuralConstraintPlan,
    diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity},
};

mod measure;
use measure::{measure, Body, Element, Measured, Vector};

#[cfg(test)]
mod tests;

/// Code of the warning that a part moves as a block on soft supports.
pub const BLOCK_MOTION_CODE: &str = "FEA_STRUCTURAL_BLOCK_MOTION";
/// Code of the warning that the movement is too large for a linear study.
pub const LARGE_MOVEMENT_CODE: &str = "FEA_STRUCTURAL_LARGE_MOVEMENT";

/// Smallest ratio of rigid motion to change of shape for a part that moves as a block.
const BLOCK_RATIO: f64 = 100.0;
/// Smallest rigid motion of a named part, as a share of the model's bounding-box diagonal.
const BLOCK_MOVEMENT: f64 = 0.025;
/// Principal strain that half the volume of a soft holding part reaches.
const SOFT_STRAIN: f64 = 0.025;
/// Local rotation from which a linear solution is several percent off.
const LARGE_ROTATION_RAD: f64 = 0.3;
/// Principal strain from which a linear solution is several percent off.
const LARGE_STRAIN: f64 = 0.2;
/// Share of a part that must exceed a large-movement limit, so that a corner or a point load
/// alone does not raise the warning.
const TAIL_SHARE: f64 = 0.05;
/// Longest part name a message quotes, in characters.
const NAME_CHARACTERS: usize = 80;

/// The warnings of one solved linear static step.
pub(super) fn diagnostics(
    model: &AnalysisModel,
    mesh: Option<&SolverMeshArtifact>,
    summary: &AssemblySummary,
    constraints: &CanonicalStructuralConstraintPlan,
    connectors: &CanonicalStructuralConnectorPlan,
    solution: &[f64],
) -> Vec<FeaDiagnostic> {
    let layout = &summary.structural_dof_layout;
    // Rows are in (node, component) order, so three translations on every node and no other
    // rows put component `c` of node `n` in row `3 n + c`.
    let translational =
        !layout.has_rotational_dofs() && layout.node_dof_count() == 3 * layout.node_count();
    let component = |node: usize, kind: StructuralDofKind| {
        layout
            .index(node, kind)
            .and_then(|row| solution.get(row))
            .copied()
    };
    let displacement = |node: usize| -> Vector {
        if translational {
            return std::array::from_fn(|axis| {
                solution.get(3 * node + axis).copied().unwrap_or(0.0)
            });
        }
        use StructuralDofKind::{Ux, Uy, Uz};
        [Ux, Uy, Uz].map(|kind| component(node, kind).unwrap_or(0.0))
    };

    let solids = &summary.structural_solid_recovery;
    let (parts, part_of) = solid_parts(mesh, solids.len());
    let element = |index: usize| {
        let (nodes, positions) = match &solids[index].geometry {
            SolidRecoveryGeometry::Tetrahedron4 {
                node_indices,
                coordinates_m,
            } => (&node_indices[..], &coordinates_m.canonical_values()[..]),
            SolidRecoveryGeometry::Tetrahedron10 {
                node_indices,
                coordinates_m,
            } => (&node_indices[..], &coordinates_m.canonical_values()[..]),
        };
        Element {
            part: part_of.get(index).copied().unwrap_or(0),
            nodes,
            positions,
        }
    };
    let solid_count = if part_of.len() == solids.len() {
        solids.len()
    } else {
        0
    };
    let measured = measure(solid_count, parts.len(), &element, &displacement);

    let mut largest = measured.largest_displacement;
    let mut rotating = 0_usize;
    let mut turned = 0_usize;
    if layout.has_rotational_dofs() {
        use StructuralDofKind::{Rx, Ry, Rz};
        for node in 0..layout.node_count() {
            largest = largest.max(measure::length(displacement(node)));
            let rotation = [Rx, Ry, Rz].map(|kind| component(node, kind));
            if rotation.iter().any(Option::is_some) {
                rotating += 1;
                let turn = measure::length(rotation.map(|value| value.unwrap_or(0.0)));
                turned += usize::from(turn >= LARGE_ROTATION_RAD);
            }
        }
    }

    let touches = |part: usize, nodes: &HashSet<usize>| {
        !nodes.is_empty()
            && (0..solid_count)
                .map(&element)
                .any(|e| e.part == part && e.nodes.iter().any(|node| nodes.contains(node)))
    };
    judge(&Movement {
        size: model_size(&measured, mesh),
        largest,
        nodes_turn: turned as f64 > TAIL_SHARE * rotating as f64,
        name: &|part| part_name(model, &parts, part),
        on_connector: &|part| touches(part, &connected_nodes(connectors)),
        driven: &|part| mesh.is_some_and(|mesh| touches(part, &driven_nodes(constraints, mesh))),
        measured,
    })
}

/// The measured movement of a model and what is known about its parts.
struct Movement<'a> {
    measured: Measured,
    /// The diagonal of the model's bounding box.
    size: Option<f64>,
    /// The largest displacement of any node.
    largest: f64,
    /// Whether the nodes of shells and beams turn beyond the large-movement limit.
    nodes_turn: bool,
    name: &'a dyn Fn(usize) -> String,
    /// Whether a spring or foundation acts on the part.
    on_connector: &'a dyn Fn(usize) -> bool,
    /// Whether the study prescribes a displacement of the part.
    driven: &'a dyn Fn(usize) -> bool,
}

fn judge(movement: &Movement<'_>) -> Vec<FeaDiagnostic> {
    let parts = &movement.measured.parts;
    let blocks = (0..parts.len())
        .filter(|&part| parts[part].moves_as_block(movement.measured.size))
        .collect::<Vec<_>>();
    let on_soft_part = |part: usize| (0..parts.len()).any(|o| o != part && parts[o].is_soft());
    let mut named = blocks
        .iter()
        .copied()
        .filter(|&part| on_soft_part(part) || (movement.on_connector)(part))
        .filter(|&part| !(movement.driven)(part))
        .collect::<Vec<_>>();
    named.sort_by(|&a, &b| {
        let (first, second) = (parts[a].block_motion, parts[b].block_motion);
        second.total_cmp(&first).then(a.cmp(&b))
    });
    // The parts the block warning accounts for: the blocks and the soft parts that hold them.
    let explained =
        |part: usize| !named.is_empty() && (blocks.contains(&part) || parts[part].is_soft());

    let mut warnings = Vec::new();
    if let Some(&first) = named.first() {
        let also_large =
            (0..parts.len()).any(|part| explained(part) && parts[part].large_movement().is_some());
        let message = block_message(
            &(movement.name)(first),
            &parts[first],
            named.len() - 1,
            also_large,
        );
        warnings.push(warning(BLOCK_MOTION_CODE, message));
    }
    let large_part = (0..parts.len())
        .filter(|&part| !explained(part))
        .find_map(|part| parts[part].large_movement().map(|cause| (part, cause)));
    // Shells and beams carried by a block that turns this far turn with it.
    let block_turns = named
        .iter()
        .any(|&part| parts[part].turn >= LARGE_ROTATION_RAD);
    let cause = match large_part {
        Some((part, cause)) => Some(cause.sentence(&(movement.name)(part))),
        None if movement.nodes_turn && !block_turns => {
            Some(LargeMovement::Rotation.sentence("the structure"))
        }
        None => None,
    };
    if let Some(cause) = cause {
        let message = large_movement_message(movement.largest, movement.size, &cause);
        warnings.push(warning(LARGE_MOVEMENT_CODE, message));
    }
    warnings
}

/// Which small-movement limit a part exceeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LargeMovement {
    Rotation,
    Strain,
}

impl LargeMovement {
    fn sentence(self, part: &str) -> String {
        let part = sentence_start(part);
        match self {
            Self::Rotation => format!(
                "{part} turns by more than {:.0} degrees in places.",
                LARGE_ROTATION_RAD.to_degrees()
            ),
            Self::Strain => format!(
                "{part} is strained by more than {:.0} % in places.",
                100.0 * LARGE_STRAIN
            ),
        }
    }
}

impl Body {
    fn is_soft(&self) -> bool {
        self.volume > 0.0 && self.soft_volume >= 0.5 * self.volume
    }

    fn moves_as_block(&self, model_size: f64) -> bool {
        model_size > 0.0
            && self.block_motion >= BLOCK_MOVEMENT * model_size
            && self.block_rms >= BLOCK_RATIO * self.shape_rms
    }

    fn large_movement(&self) -> Option<LargeMovement> {
        let limit = TAIL_SHARE * self.volume;
        if self.turned_volume > limit {
            Some(LargeMovement::Rotation)
        } else if self.strained_volume > limit {
            Some(LargeMovement::Strain)
        } else {
            None
        }
    }
}

fn warning(code: &str, message: String) -> FeaDiagnostic {
    FeaDiagnostic {
        code: code.to_string(),
        severity: FeaDiagnosticSeverity::Warning,
        message,
    }
}

fn block_message(name: &str, body: &Body, others: usize, also_large: bool) -> String {
    let motion = match (body.turns, dominant_axis(body.direction)) {
        (true, Some(axis)) => format!("turning about {axis}"),
        (true, None) => "turning".to_string(),
        (false, Some(axis)) => format!("sliding along {axis}"),
        (false, None) => "sliding".to_string(),
    };
    let others = match others {
        0 => String::new(),
        1 => " One other part also moves as a block.".to_string(),
        count => format!(" {count} other parts also move as blocks."),
    };
    let large = if also_large {
        " The movement is also too large for this study, which assumes small movements."
    } else {
        ""
    };
    format!(
        "{} moves {} as one block, {motion}, and hardly changes shape.{others} That is \
         expected for a soft mount. If {name} should be held firmly, check its supports and the \
         stiffness of whatever holds it.{large}",
        sentence_start(name),
        length_text(body.block_motion)
    )
}

fn large_movement_message(largest: f64, size: Option<f64>, cause: &str) -> String {
    let share = size
        .filter(|size| *size > 0.0)
        .map(|size| {
            format!(
                ", {} % of the model's size",
                format_significant(100.0 * largest / size, 2)
            )
        })
        .unwrap_or_default();
    format!(
        "The largest movement is {}{share}. {cause} This study assumes small movements, so its \
         displacements and stresses can be several percent off, or far more. Check the loads, \
         units and material.",
        length_text(largest)
    )
}

fn length_text(metres: f64) -> String {
    if metres >= 1.0 {
        format!("{} m", format_significant(metres, 3))
    } else {
        format!("{} mm", format_significant(1.0e3 * metres, 3))
    }
}

/// The global axis a direction follows to within about 25 degrees.
fn dominant_axis(direction: Vector) -> Option<char> {
    let length = measure::length(direction);
    ['x', 'y', 'z']
        .into_iter()
        .zip(direction)
        .find(|(_, value)| length > 0.0 && value.abs() >= 0.9 * length)
        .map(|(axis, _)| axis)
}

/// One solid part: its region in the mesh and the geometry its elements are meshed from.
struct Part<'a> {
    region: &'a PersistentEntityId,
    provenance: &'a [PersistentEntityId],
}

/// The solid parts of the mesh and the part of each element. Recovery elements follow the
/// mesh's volume elements one to one.
fn solid_parts(mesh: Option<&SolverMeshArtifact>, elements: usize) -> (Vec<Part<'_>>, Vec<usize>) {
    let Some(mesh) = mesh.filter(|mesh| mesh.topology.volume_elements.len() == elements) else {
        return (Vec::new(), Vec::new());
    };
    let mut parts = Vec::new();
    let mut index = HashMap::new();
    let part_of = mesh
        .topology
        .volume_elements
        .iter()
        .map(|element| {
            *index.entry(&element.region_id).or_insert_with(|| {
                parts.push(Part {
                    region: &element.region_id,
                    provenance: &element.provenance,
                });
                parts.len() - 1
            })
        })
        .collect();
    (parts, part_of)
}

/// The name the study gives the part: the region its material is assigned to, found through the
/// geometry the part is meshed from. A study that assigns one material to every solid names no
/// part.
fn part_name(model: &AnalysisModel, parts: &[Part<'_>], part: usize) -> String {
    let Part { region, provenance } = &parts[part];
    let name = model.material_assignments.iter().find_map(|assignment| {
        let (PropertyRegionTarget::Solid(PropertyRegionScope::Region(selection))
        | PropertyRegionTarget::Cell(PropertyRegionScope::Region(selection))) = &assignment.target
        else {
            return None;
        };
        let name = selection.region_id();
        let selected = std::iter::once(*region)
            .chain(provenance.iter())
            .any(|entity| selection.matches_persistent_entity(entity));
        (selected && PersistentEntityId::validate_analysis_selection_id(name).is_err())
            .then_some(name)
    });
    match name {
        Some(name) if name.chars().count() > NAME_CHARACTERS => {
            let kept = name.chars().take(NAME_CHARACTERS).collect::<String>();
            format!("`{kept}…`")
        }
        Some(name) => format!("`{name}`"),
        None if parts.len() == 1 => "the part".to_string(),
        None => "one of the parts".to_string(),
    }
}

/// `name` at the start of a sentence.
fn sentence_start(name: &str) -> String {
    let mut characters = name.chars();
    characters
        .next()
        .map(|first| first.to_uppercase().chain(characters).collect())
        .unwrap_or_default()
}

/// Nodes that a stiffness connector holds. A dashpot carries no static force.
fn connected_nodes(plan: &CanonicalStructuralConnectorPlan) -> HashSet<usize> {
    let mut nodes = HashSet::new();
    for entry in &plan.entries {
        match entry {
            CanonicalConnectorEntry::AxialSpring {
                primary, secondary, ..
            } => nodes.extend([primary.node_index, secondary.node_index]),
            CanonicalConnectorEntry::IsotropicGroundSpring { target, .. } => {
                nodes.insert(target.node_index);
            }
            CanonicalConnectorEntry::SurfaceNormalFoundation { quadrature, .. } => nodes.extend(
                quadrature
                    .iter()
                    .flat_map(|point| point.nodes.iter().map(|node| node.node_index)),
            ),
            CanonicalConnectorEntry::AxialDashpot { .. } => {}
        }
    }
    nodes
}

/// Nodes the study moves by a prescribed amount, directly or through a reference point.
fn driven_nodes(
    plan: &CanonicalStructuralConstraintPlan,
    mesh: &SolverMeshArtifact,
) -> HashSet<usize> {
    let mut owners = plan
        .rows
        .iter()
        .filter(|row| row.right_hand_side != 0.0)
        .flat_map(|row| row.terms.iter().map(|term| term.owner))
        .collect::<HashSet<_>>();
    if owners.is_empty() {
        return HashSet::new();
    }
    let coupled = plan
        .rows
        .iter()
        .filter(|row| row.terms.iter().any(|term| owners.contains(&term.owner)))
        .flat_map(|row| row.terms.iter().map(|term| term.owner))
        .collect::<Vec<_>>();
    owners.extend(coupled);
    use crate::constraints::CanonicalStructuralDofOwner::StructuralNode;
    mesh.topology
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| owners.contains(&StructuralNode(node.stable_identity)))
        .map(|(index, _)| index)
        .collect()
}

/// The diagonal of the model's bounding box.
fn model_size(measured: &Measured, mesh: Option<&SolverMeshArtifact>) -> Option<f64> {
    let Some(mesh) = mesh else {
        return (measured.size > 0.0).then_some(measured.size);
    };
    let mut bounds = measure::Bounds::default();
    for node in &mesh.topology.nodes {
        bounds.include(node.coordinates_m.canonical_value());
    }
    Some(bounds.diagonal())
}
