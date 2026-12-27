//! Which side of a finite-conductance thermal joint an observation reads.
//!
//! The temperature jumps across such a joint, so each of its nodes carries two values: the
//! complete temperature field holds the first side's, the interface-side field the second
//! body's. A target reads the side of the bodies it belongs to, each point of a path the side of
//! the body it lies in, and a mean over several bodies each element's or face's own side. A
//! target whose side cannot be determined is refused and both sides are named. A point exactly
//! on the joint reads the first side, and the run states which body that is. In a conjugate
//! study every output over the joint does so; the first side is the solid at a wetted wall.
use super::*;
use crate::results::field::RecoveredFieldSupport;
use runmat_analysis_core::ObservationId;
use runmat_meshing_core::{BoundaryFaceRole, PersistentEntityId};

/// Shape-function weights up to this do not make a point depend on a node. So a point is on the
/// joint up to 1e-9 of the height, above the joint, of the linear element that contains it; in a
/// quadratic element up to a quarter to the whole of that.
const NEGLIGIBLE_WEIGHT: f64 = 1.0e-9;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Side {
    First,
    Second,
    /// Points, faces or elements on both sides, with the ascending positions of those on the
    /// second.
    Split(Vec<usize>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ambiguity {
    /// The target is the joint itself.
    Joint,
    /// The target covers bodies on both sides.
    BothSides,
}

/// A target whose side is undetermined, with the bodies that meet at the joint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointRefusal {
    observation_id: String,
    ambiguity: Ambiguity,
    first: Vec<PersistentEntityId>,
    second: Vec<PersistentEntityId>,
}

impl JointRefusal {
    /// The joint itself has a value on its first side. Over bodies on both sides only an
    /// extremum has one; a mean or an integral would mix the two sides in the elements beside
    /// the joint.
    fn has_first_side_value(&self, spec: &ObservationSpec) -> bool {
        self.ambiguity == Ambiguity::Joint
            || spec.reduction.as_ref().is_some_and(|reduction| {
                matches!(
                    reduction.spatial,
                    SpatialReduction::Minimum | SpatialReduction::Maximum
                )
            })
    }

    pub(crate) fn describe(&self, name: impl Fn(&PersistentEntityId) -> String) -> String {
        let names = |ids: &[PersistentEntityId]| {
            ids.iter()
                .map(|id| format!("`{}`", name(id)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let (first, second) = (names(&self.first), names(&self.second));
        let what = match self.ambiguity {
            Ambiguity::Joint => "reads the joint itself",
            Ambiguity::BothSides => "covers bodies on both sides of the joint",
        };
        format!(
            "output `{}` {what} between {first} and {second}, where the temperature jumps and each side has its own value; select a body on one side instead",
            self.observation_id
        )
    }
}

impl std::fmt::Display for JointRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.describe(|region| region.source_topology_id.clone()))
    }
}

/// The declared fields holding the values a target sees.
pub(super) struct TargetFields<'a> {
    pub(super) source: &'a RecoveredFieldDefinition,
    /// Set when some entities of the target read the second side of a joint and others the first.
    pub(super) second: Option<ResolvedSecondSource>,
}

impl<'a> TargetFields<'a> {
    fn one(source: &'a RecoveredFieldDefinition) -> Self {
        Self {
            source,
            second: None,
        }
    }
}

/// The declared fields holding the values `target` sees: `bound` alone unless a
/// finite-conductance joint gives the target's bodies a side of their own.
pub(super) fn fields_for_target<'a>(
    spec: &ObservationSpec,
    bound: &'a RecoveredFieldDefinition,
    mut fields: impl Iterator<Item = &'a RecoveredFieldDefinition>,
    target: &ResolvedObservationTarget,
    topology: &ObservationTopology,
) -> Result<TargetFields<'a>, ObservationError> {
    let Some(side) = fields.find(|field| field.support().is_interface_side()) else {
        return Ok(TargetFields::one(bound));
    };
    let RecoveredFieldSupport::InterfaceSide {
        regions,
        interfaces,
        joint_reads_first_side,
    } = side.support()
    else {
        return Ok(TargetFields::one(bound));
    };
    let projection = topology
        .solid_projection
        .as_deref()
        .ok_or(ObservationError::Identity(
            "an interface-side field needs a mesh projection topology",
        ))?;
    let joint = Joint {
        spec,
        projection,
        regions,
        interfaces,
        joint_reads_first_side: *joint_reads_first_side,
        nodes: joint_nodes(projection, interfaces)?,
    };
    if bound.quantity() != side.quantity() || bound.location() != side.location() {
        // Element fields are single-valued in every body; only the joint's own faces, which an
        // element of each side touches, have no single owner. The flow quantities of a conjugate
        // study belong to the fluid alone.
        if !joint_reads_first_side {
            joint.refuse_joint_faces()?;
        }
        return Ok(TargetFields::one(bound));
    }
    match joint.side(target) {
        Ok(Side::First) => Ok(TargetFields::one(bound)),
        Ok(Side::Second) => Ok(TargetFields::one(side)),
        Ok(Side::Split(entities)) => Ok(TargetFields {
            source: bound,
            second: Some(ResolvedSecondSource {
                field_definition_identity: side.identity(),
                entities,
            }),
        }),
        Err(ObservationError::JointSide(refusal))
            if *joint_reads_first_side && refusal.has_first_side_value(spec) =>
        {
            Ok(TargetFields::one(bound))
        }
        Err(error) => Err(error),
    }
}

/// The names of the outputs among `specs` that have a point exactly on a joint.
pub(crate) fn outputs_on_joint<'a>(
    specs: impl Iterator<Item = &'a ObservationSpec>,
    projection: &AnalysisProjection,
    interfaces: &[PersistentEntityId],
) -> Result<Vec<&'a ObservationId>, ObservationError> {
    let mut specs = specs.peekable();
    if specs.peek().is_none() {
        return Ok(Vec::new());
    }
    let mut nodes = joint_nodes(projection, interfaces)?;
    // The solver's topology has a second copy of each joint node, with the same mesh node id, for
    // the elements of the second side.
    let ids = projection
        .nodes
        .iter()
        .zip(&nodes)
        .filter(|(_, on_joint)| **on_joint)
        .map(|(node, _)| node.node_id)
        .collect::<std::collections::BTreeSet<_>>();
    for (node, on_joint) in projection.nodes.iter().zip(&mut nodes) {
        *on_joint |= ids.contains(&node.node_id);
    }
    let mut outputs = Vec::new();
    for spec in specs {
        let positions = match &spec.target {
            ObservationTarget::Point { position } => std::slice::from_ref(position),
            ObservationTarget::Path { positions } => positions.as_slice(),
            _ => &[],
        };
        for position in positions {
            let Some(point) = projection.locate_volume_point(position.canonical_value())? else {
                continue;
            };
            if lies_on_joint(
                &nodes,
                weighted_nodes(&point.node_indices, &point.shape_values),
            ) {
                outputs.push(&spec.observation_id);
                break;
            }
        }
    }
    Ok(outputs)
}

/// A temperature output with the nodes that each of its points on a joint depends on.
type OutputJointPoints<'p> = (&'p ObservationId, Vec<Vec<usize>>);

/// For each temperature output of `plan` with a point on a joint, the nodes such points depend
/// on. `side` is the field with the second side's temperature.
pub(crate) fn joint_points<'p>(
    plan: &'p ResolvedObservationPlan,
    projection: &AnalysisProjection,
    side: &RecoveredFieldSupport,
) -> Result<Vec<OutputJointPoints<'p>>, ObservationError> {
    let RecoveredFieldSupport::InterfaceSide { interfaces, .. } = side else {
        return Ok(Vec::new());
    };
    let joint = joint_nodes(projection, interfaces)?;
    let mut outputs = Vec::new();
    for observation in &plan.observations {
        let ResolvedObservationTarget::Points { samples } = &observation.target else {
            continue;
        };
        let points = samples
            .iter()
            .filter(|sample| on_joint(sample, &joint))
            .map(|sample| {
                weighted_nodes(&sample.source_node_indices, &sample.shape_values).collect()
            })
            .collect::<Vec<_>>();
        if !points.is_empty() {
            outputs.push((&observation.spec.observation_id, points));
        }
    }
    Ok(outputs)
}

/// The nodes a point's value depends on.
fn weighted_nodes<'a>(
    nodes: &'a [usize],
    shape_values: &'a [f64],
) -> impl Iterator<Item = usize> + Clone + 'a {
    nodes
        .iter()
        .zip(shape_values)
        .filter(|(_, weight)| weight.abs() > NEGLIGIBLE_WEIGHT)
        .map(|(&node, _)| node)
}

fn lies_on_joint(joint: &[bool], weighted: impl Iterator<Item = usize>) -> bool {
    let mut weighted = weighted.peekable();
    weighted.peek().is_some() && weighted.all(|node| joint[node])
}

/// Whether both bodies of a joint touch the point.
fn on_joint(sample: &ResolvedObservationPoint, joint: &[bool]) -> bool {
    lies_on_joint(
        joint,
        weighted_nodes(&sample.source_node_indices, &sample.shape_values),
    )
}

fn joint_nodes(
    projection: &AnalysisProjection,
    interfaces: &[PersistentEntityId],
) -> Result<Vec<bool>, ObservationError> {
    let mut nodes = crate::topology::storage::reserve(projection.nodes.len())
        .map_err(|error| ObservationError::Topology(error.into()))?;
    nodes.resize(projection.nodes.len(), false);
    for face in &projection.boundary_faces {
        if is_joint(face, interfaces) {
            for &node in &face.node_indices {
                nodes[node] = true;
            }
        }
    }
    Ok(nodes)
}

fn is_joint(
    face: &crate::topology::ProjectedBoundaryFace,
    interfaces: &[PersistentEntityId],
) -> bool {
    face.role == BoundaryFaceRole::ConformalInterface
        && face
            .provenance
            .iter()
            .any(|entity| interfaces.binary_search(entity).is_ok())
}

struct Joint<'a> {
    spec: &'a ObservationSpec,
    projection: &'a AnalysisProjection,
    regions: &'a [PersistentEntityId],
    interfaces: &'a [PersistentEntityId],
    joint_reads_first_side: bool,
    nodes: Vec<bool>,
}

/// What a target's entities touch, gathered one entity at a time.
#[derive(Default)]
struct Reach {
    first_at_joint: bool,
    second_at_joint: bool,
    outside_second: bool,
}

impl Reach {
    /// The one side everything touched reads; `None` when it reads both.
    fn side(&self) -> Option<Side> {
        if !self.second_at_joint {
            // Away from the joint both fields hold the same value; the complete one has it.
            Some(Side::First)
        } else if self.first_at_joint || self.outside_second {
            None
        } else {
            Some(Side::Second)
        }
    }
}

impl Joint<'_> {
    fn side(&self, target: &ResolvedObservationTarget) -> Result<Side, ObservationError> {
        let mut reach = Reach::default();
        if let ResolvedObservationTarget::Points { samples } = target {
            let mut on_second_side = Vec::new();
            for (position, sample) in samples.iter().enumerate() {
                let weighted = weighted_nodes(&sample.source_node_indices, &sample.shape_values);
                if lies_on_joint(&self.nodes, weighted.clone()) {
                    // Both bodies touch it, so the element it was found in says nothing.
                    reach.first_at_joint = true;
                } else {
                    self.touch(&mut reach, sample.source_element_index, weighted);
                    if self.is_second(sample.source_element_index) {
                        on_second_side.push(position);
                    }
                }
            }
            return Ok(reach.side().unwrap_or(Side::Split(on_second_side)));
        }
        if let ResolvedObservationTarget::Volume {
            element_indices, ..
        } = target
        {
            for &element in element_indices {
                let nodes = &self.projection.elements[element].node_indices;
                self.touch(&mut reach, element, nodes.iter().copied());
            }
            return Ok(self.each_side(&reach, element_indices, |element| self.is_second(element)));
        }
        if let ResolvedObservationTarget::Boundary { face_indices, .. } = target {
            if self.reads_joint_with_other_faces(face_indices) {
                let mut reach = Reach::default();
                for &index in face_indices {
                    let face = &self.projection.boundary_faces[index];
                    if is_joint(face, self.interfaces) {
                        reach.first_at_joint = true;
                    } else {
                        for &element in &face.adjacent_element_indices {
                            self.touch(&mut reach, element, face.node_indices.iter().copied());
                        }
                    }
                }
                return Ok(self.each_side(&reach, face_indices, |index| {
                    let face = &self.projection.boundary_faces[index];
                    !is_joint(face, self.interfaces)
                        && face
                            .adjacent_element_indices
                            .iter()
                            .all(|&element| self.is_second(element))
                }));
            }
        }
        match &self.spec.target {
            ObservationTarget::WholeModel
            | ObservationTarget::Spatial(ExcitationTarget::WholeModel) => {
                if self
                    .spec
                    .reduction
                    .as_ref()
                    .is_some_and(|reduction| reduction.spatial != SpatialReduction::None)
                {
                    return Err(self.refuse(Ambiguity::BothSides));
                }
                // A whole nodal field keeps one value per node, the first side's.
                Ok(Side::First)
            }
            ObservationTarget::Spatial(ExcitationTarget::Region(region)) => {
                self.touch_region(&mut reach, region, target)?;
                self.decide(&reach)
            }
            ObservationTarget::RegionPair { first, second } => {
                self.touch_faces(&mut reach, first)?;
                self.touch_faces(&mut reach, second)?;
                self.decide(&reach)
            }
            // The mesh node at a point reads the first side, as a point on the joint does.
            ObservationTarget::Point { .. } => Ok(Side::First),
            // A selected node belongs to no body; one on the joint has no side.
            _ => {
                self.refuse_joint_nodes(target)?;
                Ok(Side::First)
            }
        }
    }

    /// The side of a reduction whose entities each lie on one side of the joint.
    fn each_side(
        &self,
        reach: &Reach,
        entities: &[usize],
        is_second: impl Fn(usize) -> bool,
    ) -> Side {
        reach.side().unwrap_or_else(|| {
            let second = entities
                .iter()
                .enumerate()
                .filter(|(_, &entity)| is_second(entity))
                .map(|(position, _)| position)
                .collect::<Vec<_>>();
            if second.is_empty() {
                Side::First
            } else {
                Side::Split(second)
            }
        })
    }

    /// Whether faces hold the wall of a conjugate study beside other faces. The wall reads the
    /// solid there; in a heat study a target on the joint has no side.
    fn reads_joint_with_other_faces(&self, faces: &[usize]) -> bool {
        let on_joint =
            |&index: &usize| is_joint(&self.projection.boundary_faces[index], self.interfaces);
        self.joint_reads_first_side && faces.iter().any(on_joint) && !faces.iter().all(on_joint)
    }

    fn refuse_joint_nodes(
        &self,
        target: &ResolvedObservationTarget,
    ) -> Result<(), ObservationError> {
        match target {
            ResolvedObservationTarget::Nodes { indices, .. }
                if indices.iter().any(|&node| self.nodes[node]) =>
            {
                Err(self.refuse(Ambiguity::Joint))
            }
            _ => Ok(()),
        }
    }

    fn touch_region(
        &self,
        reach: &mut Reach,
        region: &runmat_analysis_core::RegionTarget,
        target: &ResolvedObservationTarget,
    ) -> Result<(), ObservationError> {
        match region.entity_dimension {
            EntityDimension::Volume => {
                for (index, element) in self.projection.elements.iter().enumerate() {
                    if region.selects_volume_element(&element.region_id, &element.provenance) {
                        self.touch(reach, index, element.node_indices.iter().copied());
                    }
                }
                Ok(())
            }
            EntityDimension::Face => self.touch_faces(reach, region),
            _ => self.refuse_joint_nodes(target),
        }
    }

    fn touch_faces(
        &self,
        reach: &mut Reach,
        region: &runmat_analysis_core::RegionTarget,
    ) -> Result<(), ObservationError> {
        for face in self.faces(region) {
            if is_joint(face, self.interfaces) {
                return Err(self.refuse(Ambiguity::Joint));
            }
            for &element in &face.adjacent_element_indices {
                self.touch(reach, element, face.node_indices.iter().copied());
            }
        }
        Ok(())
    }

    fn faces<'b>(
        &'b self,
        region: &'b runmat_analysis_core::RegionTarget,
    ) -> impl Iterator<Item = &'b crate::topology::ProjectedBoundaryFace> + 'b {
        self.projection.boundary_faces.iter().filter(|face| {
            face.provenance
                .iter()
                .any(|entity| region.matches_persistent_entity(entity))
        })
    }

    fn refuse_joint_faces(&self) -> Result<(), ObservationError> {
        let regions = match &self.spec.target {
            ObservationTarget::Spatial(ExcitationTarget::Region(region)) => vec![region],
            ObservationTarget::RegionPair { first, second } => vec![first, second],
            _ => return Ok(()),
        };
        for region in regions {
            if region.entity_dimension == EntityDimension::Face
                && self
                    .faces(region)
                    .any(|face| is_joint(face, self.interfaces))
            {
                return Err(self.refuse(Ambiguity::Joint));
            }
        }
        Ok(())
    }

    fn is_second(&self, element: usize) -> bool {
        self.regions
            .binary_search(&self.projection.elements[element].region_id)
            .is_ok()
    }

    fn touch(&self, reach: &mut Reach, element: usize, mut nodes: impl Iterator<Item = usize>) {
        let second = self.is_second(element);
        reach.outside_second |= !second;
        if nodes.any(|node| self.nodes[node]) {
            reach.first_at_joint |= !second;
            reach.second_at_joint |= second;
        }
    }

    fn decide(&self, reach: &Reach) -> Result<Side, ObservationError> {
        reach
            .side()
            .ok_or_else(|| self.refuse(Ambiguity::BothSides))
    }

    fn refuse(&self, ambiguity: Ambiguity) -> ObservationError {
        let mut sides = [
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        ];
        for face in &self.projection.boundary_faces {
            if is_joint(face, self.interfaces) {
                for &element in &face.adjacent_element_indices {
                    sides[usize::from(self.is_second(element))]
                        .insert(&self.projection.elements[element].region_id);
                }
            }
        }
        let [first, second] = sides.map(|ids| ids.into_iter().cloned().collect());
        ObservationError::JointSide(Box::new(JointRefusal {
            observation_id: self.spec.observation_id.0.clone(),
            ambiguity,
            first,
            second,
        }))
    }
}
