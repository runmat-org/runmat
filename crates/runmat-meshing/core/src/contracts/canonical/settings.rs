//! Product-facing resolution of concise meshing settings into the canonical request.

use runmat_geometry_core::GeometryTolerancePolicy;
use serde::{Deserialize, Serialize};

use super::{
    AlgorithmVersionSet, CancellationPolicy, CurveQualityTargets, ElementOrder, MeshDimension,
    MeshSizeControl, MeshingContractError, MeshingQualityTargets, MeshingRequest,
    MeshingSizeLimits, MetricCombinationRule, MetricFieldRequest, MetricTensor3,
    SurfaceQualityTargets, VolumeQualityTargets, MESHING_REQUEST_SCHEMA_VERSION,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshingRequestSettings {
    pub element_order: ElementOrder,
    #[serde(default, skip_serializing_if = "MeshDimension::is_solid")]
    pub dimension: MeshDimension,
    #[serde(with = "runmat_types::wire_integer")]
    pub deterministic_seed: u64,
    #[serde(with = "runmat_types::physical::canonical_scalar")]
    pub target_edge_length_m: runmat_types::physical::Length,
    #[serde(with = "runmat_types::physical::canonical_scalar")]
    pub maximum_chordal_deviation_m: runmat_types::physical::Length,
    pub maximum_grading_ratio: f64,
    pub limits: MeshingSizeLimits,
    pub cancellation: CancellationPolicy,
    /// Requested element layers across thin gaps (proximity sizing). `None` keeps the canonical
    /// two layers across gaps between edges and one layer across gaps between facing faces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells_across_gap: Option<u32>,
    /// Local sizing controls on named geometry regions, ordered by control name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub size_controls: Vec<MeshSizeControl>,
    /// Graded wall layers on named face regions, ordered by control name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_layers: Vec<super::MeshBoundaryLayerControl>,
    /// Face non-orthogonality cap in degrees (`VolumeQualityTargets`). Omitted when `None` so
    /// meshes without a cap keep their identities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_non_orthogonality_degrees: Option<f64>,
    /// Graded triangles of a 2D board cross-section, meshed by the transmission-line solver.
    /// Present exactly when the mesh is on a `cross_section` geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_section: Option<CrossSectionMeshSettings>,
}

/// Mesh controls of a board cross-section. `None` fields take the solver's defaults: the edge
/// size from the smallest feature, the growth ratio 1.1, the largest size from the dielectric
/// height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossSectionMeshSettings {
    /// Element size at trace edges and corners, metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_size_m: Option<f64>,
    /// Size ratio between neighbouring elements, in (1, 2].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth: Option<f64>,
    /// Largest element size, metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_size_m: Option<f64>,
}

impl CrossSectionMeshSettings {
    pub fn validate(&self) -> Result<(), MeshingContractError> {
        for (field, value) in [
            ("cross-section edge size", self.edge_size_m),
            ("cross-section maximum size", self.max_size_m),
        ] {
            if value.is_some_and(|value| !(value.is_finite() && value > 0.0)) {
                return Err(MeshingContractError::invalid(field, "must be positive"));
            }
        }
        if self
            .growth
            .is_some_and(|growth| !(growth > 1.0 && growth <= 2.0))
        {
            return Err(MeshingContractError::invalid(
                "cross-section growth",
                "must be above 1 and at most 2",
            ));
        }
        if let (Some(edge), Some(max)) = (self.edge_size_m, self.max_size_m) {
            if edge > max {
                return Err(MeshingContractError::invalid(
                    "cross-section edge size",
                    "must not exceed max_size",
                ));
            }
        }
        Ok(())
    }
}

impl Default for MeshingRequestSettings {
    fn default() -> Self {
        Self {
            element_order: ElementOrder::Tet4,
            dimension: MeshDimension::Solid,
            deterministic_seed: 0,
            target_edge_length_m: runmat_types::physical::Length::new(0.01),
            maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.0001),
            maximum_grading_ratio: 1.3,
            limits: MeshingSizeLimits {
                maximum_nodes: 10_000_000,
                maximum_elements: 10_000_000,
                maximum_recursion_depth: 256,
            },
            cancellation: CancellationPolicy {
                maximum_checkpoint_latency_ms: 1_000,
                maximum_work_units_between_checks: 100_000,
            },
            cells_across_gap: None,
            size_controls: Vec::new(),
            boundary_layers: Vec::new(),
            maximum_non_orthogonality_degrees: None,
            cross_section: None,
        }
    }
}

/// The default target edge length as a fraction of the geometry's bounding-box diagonal: about
/// twenty elements along the diagonal. Proximity sizing adds layers across thin walls and narrow
/// gaps, so slender parts need no separate correction.
pub const DEFAULT_TARGET_EDGE_PER_DIAGONAL: f64 = 1.0 / 20.0;
/// The default maximum chordal deviation as a fraction of the target edge length. A circle of
/// radius equal to the target edge then takes about ten segments.
pub const DEFAULT_DEVIATION_PER_TARGET_EDGE: f64 = 1.0 / 20.0;

/// Target edge length and chordal deviation of one mesh, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSizes {
    pub target_edge_length_m: f64,
    pub maximum_chordal_deviation_m: f64,
}

/// Resolves the mesh sizes from the authored values and the extent of the geometry being meshed.
///
/// This is the one place that fills omitted sizes. An authored value keeps its exact meaning.
/// An omitted target is [`DEFAULT_TARGET_EDGE_PER_DIAGONAL`] of the extent's diagonal, rounded
/// to two significant digits so small differences in the measured extent leave the mesh
/// unchanged. An omitted deviation is [`DEFAULT_DEVIATION_PER_TARGET_EDGE`] of the target in
/// use, authored or derived. Without a usable extent the target falls back to the canonical
/// [`MeshingRequestSettings::default`] target.
pub fn resolve_mesh_sizes(
    authored_target_edge_length_m: Option<f64>,
    authored_maximum_chordal_deviation_m: Option<f64>,
    geometry_extent_m: Option<[f64; 3]>,
) -> MeshSizes {
    let target_edge_length_m = authored_target_edge_length_m.unwrap_or_else(|| {
        geometry_extent_m
            .and_then(geometry_scaled_target_edge_length_m)
            .unwrap_or_else(|| {
                MeshingRequestSettings::default()
                    .target_edge_length_m
                    .canonical_value()
            })
    });
    MeshSizes {
        target_edge_length_m,
        maximum_chordal_deviation_m: authored_maximum_chordal_deviation_m
            .unwrap_or(target_edge_length_m * DEFAULT_DEVIATION_PER_TARGET_EDGE),
    }
}

/// The default target edge of a geometry with the given axis-aligned extent, or `None` when
/// the extent has no finite positive diagonal.
pub fn geometry_scaled_target_edge_length_m(extent_m: [f64; 3]) -> Option<f64> {
    let diagonal = extent_m.iter().map(|x| x * x).sum::<f64>().sqrt();
    let target = diagonal * DEFAULT_TARGET_EDGE_PER_DIAGONAL;
    if !(target.is_finite() && target > 0.0) {
        return None;
    }
    // Two significant digits; dividing by an exact power of ten keeps the decimal value.
    let digits = 1 - target.log10().floor() as i32;
    let rounded = if digits >= 0 {
        let scale = 10f64.powi(digits);
        (target * scale).round() / scale
    } else {
        let scale = 10f64.powi(-digits);
        (target / scale).round() * scale
    };
    (rounded.is_finite() && rounded > 0.0).then_some(rounded)
}

impl MeshingRequestSettings {
    pub fn validate(&self) -> Result<(), MeshingContractError> {
        for (field, value) in [
            (
                "target edge length",
                self.target_edge_length_m.canonical_value(),
            ),
            (
                "maximum chordal deviation",
                self.maximum_chordal_deviation_m.canonical_value(),
            ),
            ("maximum grading ratio", self.maximum_grading_ratio),
        ] {
            if !value.is_finite() {
                return Err(MeshingContractError::invalid(field, "must be finite"));
            }
        }
        if self.target_edge_length_m.canonical_value() <= 0.0
            || self.maximum_chordal_deviation_m.canonical_value() <= 0.0
        {
            return Err(MeshingContractError::invalid(
                "meshing length settings",
                "target edge length and chordal deviation must be positive",
            ));
        }
        if self.maximum_grading_ratio < 1.0 {
            return Err(MeshingContractError::invalid(
                "maximum grading ratio",
                "must be at least one",
            ));
        }
        if self
            .cells_across_gap
            .is_some_and(|cells| !(1..=64).contains(&cells))
        {
            return Err(MeshingContractError::invalid(
                "cells across gap",
                "must be between 1 and 64",
            ));
        }
        super::validate_size_controls(&self.size_controls)?;
        super::validate_boundary_layers(&self.boundary_layers)?;
        super::validate_non_orthogonality_cap(self.maximum_non_orthogonality_degrees)?;
        if let Some(section) = &self.cross_section {
            section.validate()?;
        }
        self.limits.validate()?;
        self.cancellation.validate()
    }
}

/// Algorithm identities implemented by the production meshing host.
///
/// Worker capability admission and workload construction share this authority so an algorithm
/// upgrade cannot silently make submitted work unschedulable.
pub fn production_algorithm_versions() -> AlgorithmVersionSet {
    AlgorithmVersionSet {
        geometry: "geometry/exact-brep".into(),
        // Geometry-derived sizing is shared by curves, surfaces and volume consumers.
        curve: "curve/exact-metric-v4".into(),
        surface: "surface/exact-cdt".into(),
        plc: "plc/canonical".into(),
        tetrahedron: "tetrahedron/constrained-delaunay".into(),
        optimization: "optimization/quality-convergence".into(),
        validation: "validation/independent".into(),
    }
}

/// Resolves product settings into the one canonical request accepted by the exact DAG.
///
/// Algorithm identities are implementation facts, not user-selectable backend controls.
pub fn resolve_meshing_request(
    tolerance: GeometryTolerancePolicy,
    settings: MeshingRequestSettings,
) -> Result<MeshingRequest, MeshingContractError> {
    settings.validate()?;
    let metric = MetricTensor3::isotropic_length_m(settings.target_edge_length_m.canonical_value())
        .map_err(|error| MeshingContractError::invalid("target edge length", error.to_string()))?;
    let request = MeshingRequest {
        schema_version: MESHING_REQUEST_SCHEMA_VERSION,
        element_order: settings.element_order,
        dimension: settings.dimension,
        deterministic_seed: settings.deterministic_seed,
        algorithms: production_algorithm_versions(),
        tolerance,
        metric: MetricFieldRequest {
            wall_layers: Vec::new(),
            entity_supports: Vec::new(),
            located_sources: Vec::new(),
            combination: MetricCombinationRule::MostRestrictiveIntersection,
            global_metric: metric,
            maximum_grading_ratio: settings.maximum_grading_ratio,
            contributions: Vec::new(),
            cells_across_gap: settings.cells_across_gap,
        },
        quality: MeshingQualityTargets {
            curve: CurveQualityTargets {
                maximum_chordal_deviation_m: runmat_types::physical::Length::new(
                    settings.maximum_chordal_deviation_m.canonical_value(),
                ),
                maximum_tangent_change_degrees: 180.0,
                minimum_metric_edge_length: 0.01,
                maximum_metric_edge_length: 1.0,
            },
            surface: SurfaceQualityTargets {
                minimum_metric_edge_length: 0.01,
                minimum_metric_angle_degrees: 0.1,
                maximum_physical_aspect_ratio: 1_000.0,
                maximum_chordal_deviation_m: runmat_types::physical::Length::new(
                    settings.maximum_chordal_deviation_m.canonical_value(),
                ),
                maximum_normal_deviation_degrees: 180.0,
            },
            volume: VolumeQualityTargets {
                maximum_radius_edge_ratio: 10.0,
                // The volume's shape floor, raised to what assembly's element rigidity test
                // needs for the requested order (Tet10 slivers lose their stiffness margin
                // near s ≈ 3e-3; Tet4 keeps it far below 1e-3).
                minimum_scaled_jacobian: 0.001_f64.max(crate::assembly_minimum_scaled_jacobian(
                    settings.element_order,
                )),
                maximum_metric_edge_length: 1.0,
                maximum_non_orthogonality_degrees: settings.maximum_non_orthogonality_degrees,
            },
        },
        limits: settings.limits,
        cancellation: settings.cancellation,
        size_controls: settings.size_controls,
        boundary_layers: settings.boundary_layers,
    };
    request.validate()?;
    Ok(request)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tolerance() -> GeometryTolerancePolicy {
        GeometryTolerancePolicy {
            source_tolerance_m: runmat_types::physical::Length::new(0.0),
            absolute_floor_m: runmat_types::physical::Length::new(1.0e-12),
            model_relative_term: 1.0e-12,
            requested_deviation_m: runmat_types::physical::Length::new(1.0e-4),
            maximum_healing_displacement_m: runmat_types::physical::Length::new(1.0e-6),
        }
    }

    #[test]
    fn settings_resolve_to_a_valid_canonical_request() {
        let request = resolve_meshing_request(tolerance(), MeshingRequestSettings::default())
            .expect("default product settings should resolve");
        assert_eq!(request.element_order, ElementOrder::Tet4);
        assert_eq!(
            request.algorithms.tetrahedron,
            "tetrahedron/constrained-delaunay"
        );
        assert_eq!(request.metric.contributions, Vec::new());
        assert_eq!(request.quality.curve.maximum_metric_edge_length, 1.0);
        assert_eq!(request.quality.surface.minimum_metric_angle_degrees, 0.1);
        assert_eq!(request.quality.surface.minimum_metric_edge_length, 0.01);
        assert_eq!(
            request.quality.surface.maximum_physical_aspect_ratio,
            1_000.0
        );
        assert_eq!(request.quality.volume.maximum_metric_edge_length, 1.0);
    }

    #[test]
    fn omitted_sizes_scale_with_the_geometry() {
        let small = resolve_mesh_sizes(None, None, Some([0.09, 0.012, 0.012]));
        let large = resolve_mesh_sizes(None, None, Some([0.9, 0.12, 0.12]));
        // Diagonal 91.6 mm: target 4.58 mm rounds to 4.6 mm, deviation 0.23 mm.
        assert_eq!(small.target_edge_length_m, 0.0046);
        assert!((small.maximum_chordal_deviation_m - 0.00023).abs() < 1e-15);
        assert!((large.target_edge_length_m - 10.0 * small.target_edge_length_m).abs() < 1e-15);
        assert!(
            (large.maximum_chordal_deviation_m - 10.0 * small.maximum_chordal_deviation_m).abs()
                < 1e-15
        );
        // A 2 m rail with a 100 mm section: diagonal 2.005 m, target 100 mm.
        let rail = resolve_mesh_sizes(None, None, Some([2.0, 0.1, 0.1]));
        assert_eq!(rail.target_edge_length_m, 0.1);
    }

    #[test]
    fn authored_sizes_keep_their_meaning() {
        let extent = Some([1.0, 1.0, 1.0]);
        let both = resolve_mesh_sizes(Some(0.003), Some(0.00002), extent);
        assert_eq!(both.target_edge_length_m, 0.003);
        assert_eq!(both.maximum_chordal_deviation_m, 0.00002);
        let target_only = resolve_mesh_sizes(Some(0.004), None, extent);
        assert!((target_only.maximum_chordal_deviation_m - 0.0002).abs() < 1e-18);
        let deviation_only = resolve_mesh_sizes(None, Some(0.0001), extent);
        assert_eq!(deviation_only.target_edge_length_m, 0.087);
        assert_eq!(deviation_only.maximum_chordal_deviation_m, 0.0001);
        let unknown = resolve_mesh_sizes(None, None, None);
        assert_eq!(unknown.target_edge_length_m, 0.01);
        assert_eq!(resolve_mesh_sizes(None, None, Some([0.0; 3])), unknown);
    }

    #[test]
    fn invalid_target_length_is_rejected_before_execution() {
        let settings = MeshingRequestSettings {
            target_edge_length_m: runmat_types::physical::Length::new(0.0),
            ..MeshingRequestSettings::default()
        };
        assert!(resolve_meshing_request(tolerance(), settings).is_err());
    }

    #[test]
    fn authored_settings_reject_invalid_grading_before_geometry_resolution() {
        let settings = MeshingRequestSettings {
            maximum_grading_ratio: 0.99,
            ..MeshingRequestSettings::default()
        };
        assert!(settings.validate().is_err());
    }

    #[test]
    fn settings_contract_rejects_unknown_fields() {
        let mut value = serde_json::to_value(MeshingRequestSettings::default()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .insert("backend".into(), serde_json::Value::String("legacy".into()));
        assert!(serde_json::from_value::<MeshingRequestSettings>(value).is_err());
    }
}
