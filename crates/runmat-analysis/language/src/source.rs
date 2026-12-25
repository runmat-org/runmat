//! Host requests the `.fea` compiler makes beyond module and `.m` function sources: geometry
//! inspection and execution profiles. The general source machinery (module and function requests,
//! `FunctionFacts`, digests, identities) lives in `runmat_language::semantic::source`.
use crate::{
    ExecutionProfileIdentity, LogicalSourcePath, SourceDiagnostic, SourceDigest,
    SourceIdentityError,
};
use runmat_types::CapabilitySet;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryInspectionRequest {
    pub referrer: LogicalSourcePath,
    pub logical_path: LogicalSourcePath,
    /// Authored source units used to normalize exact topology identity.
    pub source_units: Option<runmat_geometry_core::LengthUnit>,
    pub expected_content_digest: Option<SourceDigest>,
    /// `interfaces = shared`: touching bodies join so coincident faces become shared interfaces.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shared_interfaces: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GeometryInspectionCapability {
    Topology,
    PersistentIds,
    Parameters,
    EngineeringProperties,
    MaterialCandidates,
    Regeneration,
    /// The exact geometry backend read the file's authored names (`authored_names` is complete,
    /// possibly empty), so a check can confirm `select name` regions. Separate from persistent
    /// IDs, which an AP242 exchange can supply without the exact backend.
    AuthoredNames,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryInspection {
    /// Extents measured from the already imported preview, in canonical metres. Planning
    /// evidence and the length scale of omitted mesh sizes; not an exact meshing bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_extent_m: Option<[f64; 3]>,
    /// Volume, area and sizing spectrum of the same preview, in canonical metres, for the
    /// check-time mesh estimate. Advisory evidence like the extent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_measure: Option<runmat_geometry_core::PreviewMeasure>,
    pub content_digest: SourceDigest,
    pub topology_digest: SourceDigest,
    pub capabilities: Vec<GeometryInspectionCapability>,
    pub exchange: Option<runmat_geometry_core::Ap242ExchangeInventory>,
    /// Length unit the geometry was inspected in: the authored `units`, or the
    /// single length unit the file itself declares when `units` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_units: Option<runmat_geometry_core::LengthUnit>,
    #[serde(default)]
    pub unit_evidence: runmat_geometry_core::physical::LengthUnitEvidence,
    /// Authored names in the exact model by region role (`vertex`, `edge`, `face`, `solid`), one
    /// entry per named entity (sorted), so a check can reject a `select name` that matches nothing
    /// or more entities than the region expects. Complete only with the `AuthoredNames`
    /// capability; without it the names are unknown.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub authored_names: std::collections::BTreeMap<String, Vec<String>>,
    /// Faces two solids share (`interfaces = shared`), so a check can classify the faces that
    /// join a fluid and a solid before meshing. Empty without exact shared topology.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_faces: Vec<SharedFaceInspection>,
    /// The names of every entity that carries more than one, so a check knows that regions
    /// selecting by different names can hold the same entity. Known with the `AuthoredNames`
    /// capability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_names: Vec<Vec<String>>,
    /// What the import says about a STEP file that lacks only its closing line. It is a message to
    /// the reader and no fact about the shape, so it is not serialized and enters no digest.
    #[serde(skip)]
    pub closing_line_notice: Option<String>,
}

/// A STEP file that ends without its closing line.
pub const GEOMETRY_CLOSING_LINE_MISSING: &str = "fea.host.geometry_closing_line_missing";

/// One face shared by two solids of the exact model, with the authored names of the face and of
/// the solid on each side.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedFaceInspection {
    /// Source topology ID of the exact face.
    pub face: String,
    pub face_names: Vec<String>,
    pub solid_names: [Vec<String>; 2],
}

pub trait GeometryInspectionSource {
    fn inspect(
        &self,
        request: &GeometryInspectionRequest,
    ) -> Result<GeometryInspection, SourceDiagnostic>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProfileRequest {
    pub profile: ExecutionProfileIdentity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionPlacement {
    Inline,
    Isolated,
    Durable,
    Remote,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProfileFacts {
    pub profile: ExecutionProfileIdentity,
    pub placement: ExecutionPlacement,
    pub capabilities: CapabilitySet,
}

pub trait ExecutionProfileSource {
    fn resolve(
        &self,
        request: &ExecutionProfileRequest,
    ) -> Result<ExecutionProfileFacts, SourceDiagnostic>;
}

/// What a person reads when a study outside a project uses a `.m` function.
pub const FUNCTION_NEEDS_PROJECT: &str = "This study uses a `.m` function, so it needs a project: \
    put a `runmat.toml` in its folder or a folder above it.";

pub fn remote_execution_profile_facts(
    profiles: impl IntoIterator<Item = (String, bool)>,
) -> Result<Vec<ExecutionProfileFacts>, SourceIdentityError> {
    profiles
        .into_iter()
        .map(|(name, has_accelerator)| {
            let mut capabilities = std::collections::BTreeSet::from([
                runmat_types::CapabilityRequirement::DistributedRuntime,
                runmat_types::CapabilityRequirement::ParallelRuntime,
            ]);
            if has_accelerator {
                capabilities.insert(runmat_types::CapabilityRequirement::Accelerator);
            }
            Ok(ExecutionProfileFacts {
                profile: ExecutionProfileIdentity::new(name)?,
                placement: ExecutionPlacement::Remote,
                capabilities: CapabilitySet(capabilities),
            })
        })
        .collect()
}
