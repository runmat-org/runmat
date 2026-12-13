//! Wire contracts of `fea.results_probe` (the value of one result field at picked locations)
//! and `fea.results_extrema` (the smallest and largest stored value of one result field).
//!
//! Locations name entities of the run's stored solver mesh (the canonical solver mesh artifact
//! the study published): `element` is the zero-based index into its `volume_elements`, the same
//! index a field scene's `triangle_volume_element_indices` carries, and `node` is the zero-based
//! index into its `nodes`. Positions are undeformed reference positions in metres in that mesh's
//! frame.
use crate::operations::OperationErrorEnvelope;
use serde::{Deserialize, Serialize};

/// The part of a field value an operation returns: a named component of the language's
/// observation vocabulary, or an index into the field's stored components (descriptor order) for
/// a raw entry. A vector field defaults to `magnitude`, a symmetric tensor to `von_mises`, and a
/// scalar field ignores the component. `all` returns the three components of a vector (probe
/// only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsComponent {
    Named(runmat_analysis_core::ObservationComponent),
    Index(#[serde(with = "runmat_types::wire_integer")] usize),
}

/// A point inside one volume element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisResultsProbeElementPoint {
    #[serde(with = "runmat_types::wire_integer")]
    pub element: usize,
    pub point_m: [f64; 3],
}

/// One mesh node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisResultsProbeNode {
    #[serde(with = "runmat_types::wire_integer")]
    pub node: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsProbeLocation {
    ElementPoint(AnalysisResultsProbeElementPoint),
    Node(AnalysisResultsProbeNode),
}

/// One location, answered by one probe value, or a list of locations, answered by a list of
/// slots in the same order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsProbeTarget {
    One(AnalysisResultsProbeLocation),
    Many(Vec<AnalysisResultsProbeLocation>),
}

/// `fea.results_probe` request. `solver_mesh_artifact_path` is the run's
/// `solver_mesh_artifact_path` from its study run data. The stored run record does not name its
/// mesh yet, so a request without it is refused with `MESH_REQUIRED`; the field becomes
/// unnecessary once the record names its mesh. `mode` selects the published sample of a
/// per-mode field by its mode index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisResultsProbeRequest {
    pub run_id: String,
    pub field_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_mesh_artifact_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<AnalysisResultsComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub mode: Option<usize>,
    pub at: AnalysisResultsProbeTarget,
}

/// A probed value: one number, or the three components of a vector field for `all`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsProbeQuantity {
    Scalar(f64),
    Vector([f64; 3]),
}

/// How a probed value was obtained from the stored values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisResultsProbeInterpolation {
    /// A nodal field evaluated with the element's shape functions at the point.
    ShapeFunctions,
    /// A nodal field read at a node.
    Nodal,
    /// The element's one stored value set.
    ElementConstant,
    /// The mean of the element's stored integration-point value sets.
    IntegrationPointMean,
}

/// The value of one field at one location. A complex (phasor) field reports the modulus of
/// each interpolated component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisResultsProbeValue {
    pub field_id: String,
    pub quantity: runmat_analysis_core::ObservationQuantity,
    pub unit: String,
    pub value: AnalysisResultsProbeQuantity,
    pub interpolation: AnalysisResultsProbeInterpolation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub element: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub node: Option<usize>,
    /// The probed element's node closest to the point, or the probed node.
    #[serde(with = "runmat_types::wire_integer")]
    pub nearest_node: usize,
    /// Distance from the point to the element, zero inside it. Points within the probe tolerance
    /// of the element are evaluated at the closest point of the element.
    pub distance_to_element_m: f64,
    /// Number of integration-point value sets averaged for `integration_point_mean`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub integration_point_count: Option<usize>,
}

/// The refusal of one location of a list probe; the other locations are still answered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisResultsProbeSlotError {
    pub error: OperationErrorEnvelope,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsProbeSlot {
    Value(AnalysisResultsProbeValue),
    Error(AnalysisResultsProbeSlotError),
}

/// The answer to a list of locations: one slot per location, in request order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisResultsProbeBatch {
    pub values: Vec<AnalysisResultsProbeSlot>,
}

/// `fea.results_probe` data: a value for one location, or slots for a list of locations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalysisResultsProbeData {
    One(AnalysisResultsProbeValue),
    Batch(AnalysisResultsProbeBatch),
}

/// `fea.results_extrema` request. `solver_mesh_artifact_path` is as for
/// [`AnalysisResultsProbeRequest`]. `region` is a canonical analysis selection id of a solid or
/// boundary region of the mesh (the ids a field scene's regions carry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisResultsExtremaRequest {
    pub run_id: String,
    pub field_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_mesh_artifact_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<AnalysisResultsComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub mode: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
}

/// One extreme stored value and where it is: a node, an element, or one integration point of an
/// element. `position_m` is the node position or the element's corner centroid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisResultsExtremum {
    pub value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub node: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub element: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "runmat_types::wire_integer::option")]
    pub integration_point: Option<usize>,
    pub position_m: [f64; 3],
}

/// `fea.results_extrema` data. `count` is the number of stored value sets compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisResultsExtremaData {
    pub field_id: String,
    pub quantity: runmat_analysis_core::ObservationQuantity,
    pub unit: String,
    #[serde(with = "runmat_types::wire_integer")]
    pub count: usize,
    pub min: AnalysisResultsExtremum,
    pub max: AnalysisResultsExtremum,
}
