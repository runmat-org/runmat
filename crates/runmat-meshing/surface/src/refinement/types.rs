use runmat_geometry_core::{
    ExactBRepTopology, ExactSurfaceEvaluator, GeometryEvaluationControl, PersistentEntityId,
};
use runmat_meshing_core::{MeshingCancellationSignal, MetricFieldRequest, SurfaceQualityTargets};
use runmat_meshing_curve::SharedCurveSegmentSplit;

use crate::{
    ExactFaceConstrainedDelaunay, ExactFaceDelaunayErrorKind, ExactFaceDelaunayTriangle,
    ExactFaceGeometry, ExactFaceGeometryErrorKind, ExactFaceMetricErrorKind, ExactFacePslg,
    ExactFaceTrimmedDelaunay,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExactFaceRefinementReason {
    ChordalDeviation,
    NormalDeviation,
    MetricEdgeLength,
    MetricAngle,
    PhysicalAspectRatio,
    BoundaryMetricSupport,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactFaceRefinementCandidate {
    pub source_face_id: PersistentEntityId,
    pub triangle_index: u32,
    pub triangle: ExactFaceDelaunayTriangle,
    pub reason: ExactFaceRefinementReason,
    pub uv: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExactFaceCandidateDisposition {
    Insert,
    /// A shape-only point lying on a shared exact curve: it can be neither inserted nor used to
    /// rewrite the curve, so it is withdrawn.
    Withdraw,
    SplitProtectedSegment(Box<ExactProtectedSegmentSplit>),
    SplitChartCut(Box<ExactChartCutSplit>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactProtectedSegmentSplit {
    pub source_face_id: PersistentEntityId,
    pub pslg_segment_index: u32,
    pub source_coedge_id: PersistentEntityId,
    pub curve_split: SharedCurveSegmentSplit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactChartCutSplitImage {
    pub pslg_segment_index: u32,
    pub vertex_indices: [u32; 2],
    pub midpoint_uv: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactChartCutSplit {
    pub source_face_id: PersistentEntityId,
    pub cut_id: runmat_meshing_core::StableDigest,
    pub node_id: runmat_meshing_core::StableDigest,
    pub images: [ExactChartCutSplitImage; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactFaceFeatureCollar {
    pub pslg_vertex_index: u32,
    pub incident_segment_indices: [u32; 2],
    pub feature_angle_rad: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactFaceFeatureCollars {
    pub source_face_id: PersistentEntityId,
    pub collars: Vec<ExactFaceFeatureCollar>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactFaceRefinedTopology {
    pub pslg: ExactFacePslg,
    pub constrained: ExactFaceConstrainedDelaunay,
    pub trimmed: ExactFaceTrimmedDelaunay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactFaceRefinementOptions {
    pub maximum_interior_insertions: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactFaceChartRefinementOptions {
    pub maximum_chart_cut_splits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactFaceRefinementPolicy {
    pub quality: SurfaceQualityTargets,
    pub acceptance: crate::ExactFaceAcceptanceOptions,
    pub delaunay: crate::ExactFaceDelaunayOptions,
    pub refinement: ExactFaceRefinementOptions,
}

#[derive(Clone, Copy)]
pub struct ExactFaceRefinementContext<'a> {
    pub(crate) metric_field: Option<&'a crate::ResolvedFaceMetricField>,
    pub(crate) metric_memo: Option<&'a crate::exact_metric::LocalMetricMemo<'a>>,
    pub topology: &'a ExactBRepTopology,
    pub metric_request: &'a MetricFieldRequest,
    pub evaluator: &'a dyn ExactSurfaceEvaluator,
    pub geometry_control: &'a dyn GeometryEvaluationControl,
    pub cancellation: &'a dyn MeshingCancellationSignal,
    pub boundary_coordinates: Option<&'a crate::ExactBoundaryNodeCoordinates<'a>>,
}

impl<'a> ExactFaceRefinementContext<'a> {
    pub fn new(
        topology: &'a ExactBRepTopology,
        metric_request: &'a MetricFieldRequest,
        evaluator: &'a dyn ExactSurfaceEvaluator,
        geometry_control: &'a dyn GeometryEvaluationControl,
        cancellation: &'a dyn MeshingCancellationSignal,
    ) -> Self {
        Self {
            metric_field: None,
            metric_memo: None,
            topology,
            metric_request,
            evaluator,
            geometry_control,
            cancellation,
            boundary_coordinates: None,
        }
    }
    pub fn with_boundary_coordinates(
        mut self,
        coordinates: &'a crate::ExactBoundaryNodeCoordinates<'a>,
    ) -> Self {
        self.boundary_coordinates = Some(coordinates);
        self
    }
    pub(crate) fn geometry_context(self) -> crate::ExactFaceGeometryContext<'a> {
        crate::ExactFaceGeometryContext {
            metric_field: self.metric_field,
            metric_memo: self.metric_memo,
            topology: self.topology,
            metric_request: self.metric_request,
            evaluator: self.evaluator,
            control: self.geometry_control,
            boundary_coordinates: self.boundary_coordinates,
        }
    }
}

impl Default for ExactFaceRefinementOptions {
    fn default() -> Self {
        Self {
            maximum_interior_insertions: 1_000_000,
        }
    }
}

impl Default for ExactFaceChartRefinementOptions {
    fn default() -> Self {
        Self {
            maximum_chart_cut_splits: 1_000_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactFaceRefinedMesh {
    pub topology: ExactFaceRefinedTopology,
    pub geometry: ExactFaceGeometry,
    pub feature_collars: ExactFaceFeatureCollars,
    pub interior_insertion_count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExactFaceChartRefinedMesh {
    pub chart_id: runmat_meshing_core::StableDigest,
    pub mesh: ExactFaceRefinedMesh,
    pub chart_cut_split_count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExactFaceChartRefinementOutcome {
    Converged(Box<ExactFaceChartRefinedMesh>),
    RequiresCurveSplits {
        chart_id: runmat_meshing_core::StableDigest,
        splits: Vec<ExactProtectedSegmentSplit>,
        completed_interior_insertions: u32,
        completed_chart_cut_splits: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExactFaceRefinementOutcome {
    Converged(Box<ExactFaceRefinedMesh>),
    /// The global shared curve must be rebuilt before this face is restarted. Any provisional
    /// face-owned insertions are intentionally not authoritative across that boundary change.
    RequiresCurveSplits {
        splits: Vec<ExactProtectedSegmentSplit>,
        completed_interior_insertions: u32,
    },
    RequiresChartCutSplit {
        split: Box<ExactChartCutSplit>,
        completed_interior_insertions: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactFaceRefinementErrorKind {
    InvalidOptions,
    InvalidQuality,
    InvalidGeometry,
    UnsatisfiedQuality,
    Metric(ExactFaceMetricErrorKind),
    Geometry(ExactFaceGeometryErrorKind),
    Delaunay(ExactFaceDelaunayErrorKind),
    ResourceLimit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactFaceRefinementError {
    pub kind: ExactFaceRefinementErrorKind,
    pub source_face_id: PersistentEntityId,
    pub reason: String,
}

impl ExactFaceRefinementError {
    pub(super) fn new(
        kind: ExactFaceRefinementErrorKind,
        source_face_id: &PersistentEntityId,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            source_face_id: source_face_id.clone(),
            reason: reason.into(),
        }
    }
}

impl std::fmt::Display for ExactFaceRefinementError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "exact face refinement {:?} for {:?}: {}",
            self.kind, self.source_face_id, self.reason
        )
    }
}

impl std::error::Error for ExactFaceRefinementError {}
