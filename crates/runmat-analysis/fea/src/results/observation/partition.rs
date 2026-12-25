use std::num::NonZeroU32;

use runmat_analysis_core::{ObservationCostEstimate, ObservationId};
use runmat_canonical_codec::{decode_contract, encode_contract};
use runmat_execution::Digest;
use runmat_meshing_core::StableDigest;
use serde::{Deserialize, Serialize};

use crate::results::field::RecoveredFieldEntityDomain;

use super::{
    contract::{OBSERVATION_LIMITS, OBSERVATION_PREFIX},
    ObservationError, ResolvedObservationPlan, ResolvedObservationTarget,
};

pub const DEFAULT_MAXIMUM_OBSERVATION_PARTITIONS: u32 = 64;

/// Portable execution policy for observation work.
///
/// The limit belongs to the numerical workload so resource admission, task fan-out, retries, and
/// replay all derive the same canonical partition plan. A value of one is the explicit serial
/// policy; callers never select partitioning through an unbound scheduler hint.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationExecutionPolicy {
    maximum_partitions_per_observation: NonZeroU32,
}

impl ObservationExecutionPolicy {
    pub const fn canonical(maximum_partitions_per_observation: NonZeroU32) -> Self {
        Self {
            maximum_partitions_per_observation,
        }
    }

    pub const fn serial() -> Self {
        Self::canonical(NonZeroU32::MIN)
    }

    pub const fn scalable() -> Self {
        let Some(maximum) = NonZeroU32::new(DEFAULT_MAXIMUM_OBSERVATION_PARTITIONS) else {
            unreachable!()
        };
        Self::canonical(maximum)
    }

    pub const fn maximum_partitions_per_observation(self) -> NonZeroU32 {
        self.maximum_partitions_per_observation
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationPartitionPlanIdentity(Digest);

impl ObservationPartitionPlanIdentity {
    pub const fn digest(self) -> Digest {
        self.0
    }

    /// The one-partition plan of a directly evaluated observation.
    pub(super) const fn derived(digest: Digest) -> Self {
        Self(digest)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationPartitionIdentity(Digest);

impl ObservationPartitionIdentity {
    pub const fn digest(self) -> Digest {
        self.0
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ObservationPartitionTarget {
    Nodes {
        indices: Vec<usize>,
        identities: Vec<StableDigest>,
    },
    Elements {
        domain: RecoveredFieldEntityDomain,
        indices: Vec<usize>,
        identities: Vec<StableDigest>,
    },
    Points {
        sample_ordinals: Vec<usize>,
        identities: Vec<StableDigest>,
    },
    Volume {
        element_indices: Vec<usize>,
        element_identities: Vec<StableDigest>,
    },
    Boundary {
        face_indices: Vec<usize>,
        face_identities: Vec<StableDigest>,
    },
    /// A slice of a paired boundary target; its first `first_count` faces belong to the first
    /// region.
    BoundaryPair {
        face_indices: Vec<usize>,
        face_identities: Vec<StableDigest>,
        first_count: usize,
    },
    Connectors {
        indices: Vec<usize>,
        identities: Vec<StableDigest>,
    },
    ConstraintGroups {
        indices: Vec<usize>,
        identities: Vec<StableDigest>,
    },
}

impl ObservationPartitionTarget {
    pub fn entity_count(&self) -> usize {
        match self {
            Self::Nodes { indices, .. } | Self::Elements { indices, .. } => indices.len(),
            Self::Points {
                sample_ordinals, ..
            } => sample_ordinals.len(),
            Self::Volume {
                element_indices, ..
            } => element_indices.len(),
            Self::Boundary { face_indices, .. } | Self::BoundaryPair { face_indices, .. } => {
                face_indices.len()
            }
            Self::Connectors { indices, .. } => indices.len(),
            Self::ConstraintGroups { indices, .. } => indices.len(),
        }
    }

    pub fn identities(&self) -> &[StableDigest] {
        match self {
            Self::Nodes { identities, .. }
            | Self::Elements { identities, .. }
            | Self::Points { identities, .. } => identities,
            Self::Volume {
                element_identities, ..
            } => element_identities,
            Self::Boundary {
                face_identities, ..
            }
            | Self::BoundaryPair {
                face_identities, ..
            } => face_identities,
            Self::Connectors { identities, .. } => identities,
            Self::ConstraintGroups { identities, .. } => identities,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationPartition {
    pub identity: ObservationPartitionIdentity,
    pub ordinal: u32,
    pub target: ObservationPartitionTarget,
}

/// The content of an observation partition plan. Contents grant nothing: only the canonical
/// derivation or `ObservationPartitionPlan::try_from` (which re-derives every identity) seals them.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationPartitionPlanContents {
    pub schema_version: u16,
    pub identity: ObservationPartitionPlanIdentity,
    pub observation_plan: super::ResolvedObservationPlanIdentity,
    pub topology_digest: Digest,
    pub observation_id: ObservationId,
    pub partitions: Vec<ObservationPartition>,
    pub resource_cost: ObservationCostEstimate,
}

/// A partition plan whose plan and partition identities match its contents. Sealed at the
/// canonical derivation or at decode; read-only afterwards, so `validate_for` compares contents
/// against the resolved plan without hashing anything.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(try_from = "ObservationPartitionPlanContents")]
pub struct ObservationPartitionPlan {
    contents: ObservationPartitionPlanContents,
}

/// Encodes exactly as its contents (the wire form is unchanged).
impl Serialize for ObservationPartitionPlan {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.contents.serialize(serializer)
    }
}

impl std::ops::Deref for ObservationPartitionPlan {
    type Target = ObservationPartitionPlanContents;

    fn deref(&self) -> &Self::Target {
        &self.contents
    }
}

impl TryFrom<ObservationPartitionPlanContents> for ObservationPartitionPlan {
    type Error = ObservationError;

    fn try_from(contents: ObservationPartitionPlanContents) -> Result<Self, Self::Error> {
        contents.validate_structure()?;
        Ok(Self { contents })
    }
}

impl ObservationPartitionPlan {
    /// Give up the seal to edit the contents; re-sealing validates them again.
    pub fn into_contents(self) -> ObservationPartitionPlanContents {
        self.contents
    }

    /// The canonical partitioning of one observation of a (sealed) resolved plan.
    pub fn derive(
        plan: &ResolvedObservationPlan,
        observation_id: &ObservationId,
        policy: ObservationExecutionPolicy,
    ) -> Result<Self, ObservationError> {
        let observation = plan
            .observations
            .iter()
            .find(|candidate| &candidate.spec.observation_id == observation_id)
            .ok_or_else(|| {
                ObservationError::Invalid(
                    "observation partition plan names an absent observation".into(),
                )
            })?;
        let requested = usize::min(
            observation.target.selected_entity_count(),
            policy.maximum_partitions_per_observation().get() as usize,
        );
        let slices = canonical_slices(observation, requested);
        let partition_count = slices.len();
        let mut partitions = Vec::with_capacity(partition_count);
        for (ordinal, slice) in slices.into_iter().enumerate() {
            let target = partition_target(&observation.target, &slice);
            let ordinal = u32::try_from(ordinal)
                .map_err(|_| ObservationError::Limit("observation partition ordinal"))?;
            let identity = derive_partition_identity(
                plan.identity,
                plan.topology_digest,
                observation_id,
                ordinal,
                &target,
            )?;
            partitions.push(ObservationPartition {
                identity,
                ordinal,
                target,
            });
        }
        let mut partition_plan = ObservationPartitionPlanContents {
            schema_version: 1,
            identity: ObservationPartitionPlanIdentity(Digest::sha256([])),
            observation_plan: plan.identity,
            topology_digest: plan.topology_digest,
            observation_id: observation_id.clone(),
            partitions,
            resource_cost: partitioned_resource_cost(observation, partition_count)?,
        };
        partition_plan.identity = partition_plan.derive_identity()?;
        // Identities were just derived from this content; check only the shape.
        partition_plan.validate_shape()?;
        Ok(Self {
            contents: partition_plan,
        })
    }

    /// Both plans are sealed: every identity matches its contents and the resolved plan's
    /// observations were validated when it was resolved or decoded. So the canonical derivation
    /// for this partition count reproduces this plan exactly when the plan names the resolved
    /// plan and its contents equal the canonical slices and cost, and no identity is hashed again.
    pub fn validate_for(&self, plan: &ResolvedObservationPlan) -> Result<(), ObservationError> {
        if self.observation_plan != plan.identity || self.topology_digest != plan.topology_digest {
            return Err(ObservationError::Identity(
                "observation partition plan names a different resolved plan",
            ));
        }
        if self.partitions.is_empty() {
            return Err(ObservationError::Invalid(
                "observation partition plan is empty".into(),
            ));
        }
        let observation = plan
            .observations
            .iter()
            .find(|candidate| candidate.spec.observation_id == self.observation_id)
            .ok_or_else(|| {
                ObservationError::Invalid(
                    "observation partition plan names an absent observation".into(),
                )
            })?;
        let entity_count = observation.target.selected_entity_count();
        let partition_count = self.partitions.len();
        let slices = canonical_slices(observation, partition_count.min(entity_count));
        let canonical = slices.len() == partition_count
            && self.partitions.iter().zip(slices).enumerate().all(
                |(ordinal, (partition, slice))| {
                    partition.ordinal as usize == ordinal
                        && partition_target_matches(&observation.target, &slice, &partition.target)
                },
            )
            && self.resource_cost == partitioned_resource_cost(observation, partition_count)?;
        if !canonical {
            return Err(ObservationError::Identity(
                "observation partition ownership does not cover the canonical target exactly",
            ));
        }
        Ok(())
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, ObservationError> {
        Ok(encode_contract(
            OBSERVATION_PREFIX,
            "observation-partition-plan",
            self,
            OBSERVATION_LIMITS,
        )?)
    }

    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, ObservationError> {
        Ok(decode_contract(
            OBSERVATION_PREFIX,
            "observation-partition-plan",
            bytes,
            OBSERVATION_LIMITS,
        )?)
    }
}

impl ObservationPartitionPlanContents {
    /// Metadata and per-partition shape, without hashing any identity.
    fn validate_shape(&self) -> Result<(), ObservationError> {
        if self.schema_version != 1
            || self.observation_id.0.trim().is_empty()
            || self.partitions.is_empty()
            || self.resource_cost.operation_count == 0
            || self.resource_cost.peak_resident_bytes == 0
            || self.resource_cost.stored_bytes == 0
            || self.resource_cost.transfer_bytes == 0
        {
            return Err(ObservationError::Invalid(
                "observation partition plan metadata or identity is invalid".into(),
            ));
        }
        for (ordinal, partition) in self.partitions.iter().enumerate() {
            if partition.ordinal as usize != ordinal
                || partition.target.entity_count() == 0
                || partition.target.entity_count() != partition.target.identities().len()
            {
                return Err(ObservationError::Invalid(
                    "observation partition metadata or identity is invalid".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), ObservationError> {
        self.validate_shape()?;
        if self.identity != self.derive_identity()? {
            return Err(ObservationError::Invalid(
                "observation partition plan metadata or identity is invalid".into(),
            ));
        }
        for partition in &self.partitions {
            if partition.identity
                != derive_partition_identity(
                    self.observation_plan,
                    self.topology_digest,
                    &self.observation_id,
                    partition.ordinal,
                    &partition.target,
                )?
            {
                return Err(ObservationError::Invalid(
                    "observation partition metadata or identity is invalid".into(),
                ));
            }
        }
        Ok(())
    }

    fn derive_identity(&self) -> Result<ObservationPartitionPlanIdentity, ObservationError> {
        let bytes = encode_contract(
            OBSERVATION_PREFIX,
            "observation-partition-plan-identity",
            &(
                self.schema_version,
                self.observation_plan,
                self.topology_digest,
                &self.observation_id,
                &self.partitions,
                self.resource_cost,
            ),
            OBSERVATION_LIMITS,
        )?;
        Ok(ObservationPartitionPlanIdentity(Digest::sha256(bytes)))
    }
}

/// The positions of a target's entities that one partition covers.
enum Slice {
    Run(std::ops::Range<usize>),
    Listed(Vec<usize>),
}

impl Slice {
    fn len(&self) -> usize {
        match self {
            Self::Run(run) => run.len(),
            Self::Listed(positions) => positions.len(),
        }
    }

    fn halves(&self) -> [Self; 2] {
        match self {
            Self::Run(run) => {
                let middle = run.start + run.len() / 2;
                [Self::Run(run.start..middle), Self::Run(middle..run.end)]
            }
            Self::Listed(positions) => {
                let (first, second) = positions.split_at(positions.len() / 2);
                [Self::Listed(first.to_vec()), Self::Listed(second.to_vec())]
            }
        }
    }

    fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        let (run, listed) = match self {
            Self::Run(run) => (run.clone(), &[][..]),
            Self::Listed(positions) => (0..0, &positions[..]),
        };
        run.chain(listed.iter().copied())
    }

    fn take<T: Clone>(&self, values: &[T]) -> Vec<T> {
        match self {
            Self::Run(run) => values[run.clone()].to_vec(),
            Self::Listed(positions) => positions
                .iter()
                .map(|&position| values[position].clone())
                .collect(),
        }
    }

    /// `part` equals `take(values)`, compared in place.
    fn covers<T: PartialEq>(&self, values: &[T], part: &[T]) -> bool {
        match self {
            Self::Run(run) => values.get(run.clone()) == Some(part),
            Self::Listed(positions) => positions
                .iter()
                .map(|&position| values.get(position))
                .eq(part.iter().map(Some)),
        }
    }

    /// How many of the target's first `count` entities a run covers.
    fn before(&self, count: usize) -> usize {
        match self {
            Self::Run(run) => count.clamp(run.start, run.end) - run.start,
            Self::Listed(positions) => positions.partition_point(|&position| position < count),
        }
    }
}

/// The canonical slices of an observation's target. One source field gives `count` equal runs.
/// With two source fields each slice reads one: a path, whose values keep their order, is cut
/// wherever the next point reads the other field; a reduction, whose sums have no order, takes
/// each field's entities together. The longest slices are then halved up to `count`.
fn canonical_slices(observation: &super::ResolvedObservation, count: usize) -> Vec<Slice> {
    let entities = observation.target.selected_entity_count();
    let Some(second) = &observation.second_source else {
        return (0..count)
            .map(|ordinal| Slice::Run(ordinal * entities / count..(ordinal + 1) * entities / count))
            .collect();
    };
    let mut slices = Vec::new();
    if matches!(observation.target, ResolvedObservationTarget::Points { .. }) {
        let mut start = 0;
        for run in second.entities.chunk_by(|a, b| a + 1 == *b) {
            let (first, end) = (run[0], run[0] + run.len());
            if start < first {
                slices.push(Slice::Run(start..first));
            }
            slices.push(Slice::Run(first..end));
            start = end;
        }
        if start < entities {
            slices.push(Slice::Run(start..entities));
        }
    } else {
        let mut others = second.entities.iter().copied().peekable();
        let first = (0..entities)
            .filter(|position| others.next_if_eq(position).is_none())
            .collect();
        slices.push(Slice::Listed(first));
        slices.push(Slice::Listed(second.entities.clone()));
    }
    while slices.len() < count {
        let Some(longest) = (0..slices.len())
            .rev()
            .max_by_key(|&index| slices[index].len())
            .filter(|&index| slices[index].len() > 1)
        else {
            break;
        };
        let halves = slices[longest].halves();
        slices.splice(longest..=longest, halves);
    }
    slices
}

/// The cost of the partitions actually made. A target with fewer entities than the execution
/// allows partitions has fewer of them, so the policy's limit does not enter.
fn partitioned_resource_cost(
    observation: &super::ResolvedObservation,
    partition_count: usize,
) -> Result<ObservationCostEstimate, ObservationError> {
    let partitions = u64::try_from(partition_count)
        .map_err(|_| ObservationError::Limit("observation partition count"))?;
    let extra_partitions = partitions.saturating_sub(1);
    let produced_samples = u64::try_from(observation.sample_bounds.maximum_produced_samples)
        .map_err(|_| ObservationError::Limit("observation produced samples"))?;
    let stored_bytes = observation
        .resolved_cost
        .stored_bytes
        .checked_mul(partitions)
        .ok_or(ObservationError::Limit(
            "observation partition retained bytes",
        ))?;
    let transfer_bytes = observation
        .resolved_cost
        .peak_resident_bytes
        .checked_mul(extra_partitions)
        .and_then(|extra| observation.resolved_cost.transfer_bytes.checked_add(extra))
        .ok_or(ObservationError::Limit(
            "observation partition transfer bytes",
        ))?;
    let spatial_collectives = if observation
        .spec
        .reduction
        .as_ref()
        .is_some_and(|reduction| reduction.spatial != runmat_analysis_core::SpatialReduction::None)
    {
        extra_partitions
            .checked_mul(produced_samples)
            .ok_or(ObservationError::Limit(
                "observation partition collective count",
            ))?
    } else {
        0
    };
    let series_collectives = if observation
        .spec
        .reduction
        .as_ref()
        .is_some_and(|reduction| reduction.series != runmat_analysis_core::SeriesReduction::None)
    {
        produced_samples.min(partitions).saturating_sub(1)
    } else {
        0
    };
    let collective_count =
        spatial_collectives
            .checked_add(series_collectives)
            .ok_or(ObservationError::Limit(
                "observation partition collective count",
            ))?;
    Ok(ObservationCostEstimate {
        operation_count: observation.resolved_cost.operation_count,
        peak_resident_bytes: observation.resolved_cost.peak_resident_bytes,
        stored_bytes,
        transfer_bytes,
        collective_count,
    })
}

fn partition_target(
    target: &ResolvedObservationTarget,
    slice: &Slice,
) -> ObservationPartitionTarget {
    match target {
        ResolvedObservationTarget::Nodes {
            indices,
            identities,
        } => ObservationPartitionTarget::Nodes {
            indices: slice.take(indices),
            identities: slice.take(identities),
        },
        ResolvedObservationTarget::Elements {
            domain,
            indices,
            identities,
        } => ObservationPartitionTarget::Elements {
            domain: *domain,
            indices: slice.take(indices),
            identities: slice.take(identities),
        },
        ResolvedObservationTarget::Points { samples } => ObservationPartitionTarget::Points {
            sample_ordinals: slice.positions().collect(),
            identities: slice
                .positions()
                .map(|position| samples[position].identity)
                .collect(),
        },
        ResolvedObservationTarget::Volume {
            element_indices,
            element_identities,
        } => ObservationPartitionTarget::Volume {
            element_indices: slice.take(element_indices),
            element_identities: slice.take(element_identities),
        },
        ResolvedObservationTarget::Boundary {
            face_indices,
            face_identities,
        } => ObservationPartitionTarget::Boundary {
            face_indices: slice.take(face_indices),
            face_identities: slice.take(face_identities),
        },
        ResolvedObservationTarget::BoundaryPair {
            face_indices,
            face_identities,
            first_count,
        } => ObservationPartitionTarget::BoundaryPair {
            face_indices: slice.take(face_indices),
            face_identities: slice.take(face_identities),
            first_count: slice.before(*first_count),
        },
        ResolvedObservationTarget::ConstraintGroups {
            indices,
            identities,
        } => ObservationPartitionTarget::ConstraintGroups {
            indices: slice.take(indices),
            identities: slice.take(identities),
        },
        ResolvedObservationTarget::Connectors {
            indices,
            identities,
        } => ObservationPartitionTarget::Connectors {
            indices: slice.take(indices),
            identities: slice.take(identities),
        },
    }
}

/// `target` equals `partition_target(resolved, slice)`, compared in place.
fn partition_target_matches(
    resolved: &ResolvedObservationTarget,
    slice: &Slice,
    target: &ObservationPartitionTarget,
) -> bool {
    match (resolved, target) {
        (
            ResolvedObservationTarget::Nodes {
                indices,
                identities,
            },
            ObservationPartitionTarget::Nodes {
                indices: part_indices,
                identities: part_identities,
            },
        )
        | (
            ResolvedObservationTarget::Connectors {
                indices,
                identities,
            },
            ObservationPartitionTarget::Connectors {
                indices: part_indices,
                identities: part_identities,
            },
        )
        | (
            ResolvedObservationTarget::ConstraintGroups {
                indices,
                identities,
            },
            ObservationPartitionTarget::ConstraintGroups {
                indices: part_indices,
                identities: part_identities,
            },
        )
        | (
            ResolvedObservationTarget::Volume {
                element_indices: indices,
                element_identities: identities,
            },
            ObservationPartitionTarget::Volume {
                element_indices: part_indices,
                element_identities: part_identities,
            },
        )
        | (
            ResolvedObservationTarget::Boundary {
                face_indices: indices,
                face_identities: identities,
            },
            ObservationPartitionTarget::Boundary {
                face_indices: part_indices,
                face_identities: part_identities,
            },
        ) => slice.covers(indices, part_indices) && slice.covers(identities, part_identities),
        (
            ResolvedObservationTarget::BoundaryPair {
                face_indices: indices,
                face_identities: identities,
                first_count,
            },
            ObservationPartitionTarget::BoundaryPair {
                face_indices: part_indices,
                face_identities: part_identities,
                first_count: part_first_count,
            },
        ) => {
            slice.covers(indices, part_indices)
                && slice.covers(identities, part_identities)
                && slice.before(*first_count) == *part_first_count
        }
        (
            ResolvedObservationTarget::Elements {
                domain,
                indices,
                identities,
            },
            ObservationPartitionTarget::Elements {
                domain: part_domain,
                indices: part_indices,
                identities: part_identities,
            },
        ) => {
            domain == part_domain
                && slice.covers(indices, part_indices)
                && slice.covers(identities, part_identities)
        }
        (
            ResolvedObservationTarget::Points { samples },
            ObservationPartitionTarget::Points {
                sample_ordinals,
                identities,
            },
        ) => {
            let Slice::Run(run) = slice else {
                return false;
            };
            sample_ordinals.iter().copied().eq(run.clone())
                && samples.get(run.clone()).is_some_and(|samples| {
                    samples
                        .iter()
                        .map(|sample| sample.identity)
                        .eq(identities.iter().copied())
                })
        }
        _ => false,
    }
}

fn derive_partition_identity(
    plan: super::ResolvedObservationPlanIdentity,
    topology_digest: Digest,
    observation_id: &ObservationId,
    ordinal: u32,
    target: &ObservationPartitionTarget,
) -> Result<ObservationPartitionIdentity, ObservationError> {
    let bytes = encode_contract(
        OBSERVATION_PREFIX,
        "observation-partition-identity",
        &(plan, topology_digest, observation_id, ordinal, target),
        OBSERVATION_LIMITS,
    )?;
    Ok(ObservationPartitionIdentity(Digest::sha256(bytes)))
}
