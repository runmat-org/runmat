//! Graded wall layers: fine cells on a wall that grow geometrically away from it.
//!
//! A wall layer asks for cells of height `first_height` against a face, each following layer
//! `growth` times taller, for `layers` layers. The size field realizes it as isotropic sizing
//! graded by the distance `d` from the face's realized triangles:
//!
//! - on the face, and on the edges that bound it, the target edge length is
//!   `s1 = first_height / c`, where `c` is the mean height of a cell standing on a wall triangle
//!   per unit target edge length (see [`WALL_CELL_HEIGHT_PER_EDGE_LENGTH`]), so the cells against
//!   the wall are `first_height` tall on average;
//! - inside the layers (`d <= T`, `T = first_height * (growth^layers - 1) / (growth - 1)`, the
//!   total height of the layers) the size is `s1 + (growth - 1) * d / c`. Layer `k` then starts
//!   at height `first_height * (growth^k - 1) / (growth - 1)` with cells `growth^k` times the
//!   first;
//! - beyond the layers the size grows from `s1 * growth^layers` at the request's maximum
//!   grading ratio, like any other graded source, until the rest of the field governs.
//!
//! The law replaces the request's grading ratio for this source only, so a layer can grow
//! faster or slower than the rest of the mesh. Every family meshes through the same law.
use super::*;

/// Mean height of a cell standing on a wall triangle, per unit target edge length.
///
/// A regular tetrahedron with unit edges is `sqrt(2/3) = 0.816` tall, but the mesher stops
/// refining once every edge is within its target, so realized edges average about 0.76 of the
/// target and a wall cell stands about 0.755 of its mean edge length tall. Measured on the
/// layered pipe (`occt_boundary_layers`, 12,948 wall cells at a 0.0735 m target edge): mean
/// height 0.0420 m, 0.571 of the target edge length.
pub const WALL_CELL_HEIGHT_PER_EDGE_LENGTH: f64 = 0.571;

/// Largest accepted ratio between consecutive layer heights.
pub const MAXIMUM_WALL_LAYER_GROWTH: f64 = 2.0;

/// Largest accepted number of graded layers.
pub const MAXIMUM_WALL_LAYERS: u32 = 64;

/// Graded wall layers on one face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricWallLayer {
    /// The wall face.
    pub entity_id: PersistentEntityId,
    /// Height of the cells against the wall.
    pub first_height_m: f64,
    /// Ratio between the heights of consecutive layers, from 1 to 2.
    pub growth: f64,
    /// Number of graded layers, from 1 to 64.
    pub layers: u32,
}

impl MetricWallLayer {
    pub fn validate(&self) -> Result<(), MetricContractError> {
        self.entity_id
            .validate()
            .map_err(|error| MetricContractError::invalid(error.field, error.reason))?;
        if self.entity_id.kind != PersistentEntityKind::Face {
            return Err(MetricContractError::invalid(
                "wall layer",
                "only faces carry wall layers",
            ));
        }
        if !self.first_height_m.is_finite() || self.first_height_m <= 0.0 {
            return Err(MetricContractError::invalid(
                "wall layer first height",
                "must be finite and greater than zero",
            ));
        }
        if !self.growth.is_finite() || !(1.0..=MAXIMUM_WALL_LAYER_GROWTH).contains(&self.growth) {
            return Err(MetricContractError::invalid(
                "wall layer growth",
                "must be from 1 to 2",
            ));
        }
        if !(1..=MAXIMUM_WALL_LAYERS).contains(&self.layers) {
            return Err(MetricContractError::invalid(
                "wall layer count",
                "must be from 1 to 64",
            ));
        }
        Ok(())
    }

    /// Edge length on the wall: a regular cell standing on it is `first_height_m` tall.
    pub fn first_edge_length_m(&self) -> f64 {
        self.first_height_m / WALL_CELL_HEIGHT_PER_EDGE_LENGTH
    }

    /// Total height of the graded layers.
    pub fn thickness_m(&self) -> f64 {
        if self.growth == 1.0 {
            self.first_height_m * f64::from(self.layers)
        } else {
            self.first_height_m * (self.growth.powi(self.layers as i32) - 1.0) / (self.growth - 1.0)
        }
    }
}

pub(super) fn validate_wall_layers(layers: &[MetricWallLayer]) -> Result<(), MetricContractError> {
    if layers.len() > 65_536 {
        return Err(MetricContractError::invalid(
            "wall layers",
            "must contain at most 65536 entries",
        ));
    }
    for layer in layers {
        layer.validate()?;
    }
    if layers
        .windows(2)
        .any(|pair| pair[0].entity_id >= pair[1].entity_id)
    {
        return Err(MetricContractError::invalid(
            "wall layers",
            "must be unique and ordered by face identity",
        ));
    }
    Ok(())
}

/// Edge length as a function of the distance from the wall (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct WallLayerLaw {
    first_m: f64,
    slope: f64,
    thickness_m: f64,
    outer_m: f64,
    outer_slope: f64,
}

impl WallLayerLaw {
    pub(super) fn new(layer: &MetricWallLayer, maximum_grading_ratio: f64) -> Self {
        let first_m = layer.first_edge_length_m();
        let thickness_m = layer.thickness_m();
        let slope = (layer.growth - 1.0) / WALL_CELL_HEIGHT_PER_EDGE_LENGTH;
        Self {
            first_m,
            slope,
            thickness_m,
            outer_m: first_m + slope * thickness_m,
            outer_slope: (maximum_grading_ratio - 1.0).max(0.0),
        }
    }

    pub(super) fn first_m(&self) -> f64 {
        self.first_m
    }

    /// Edge length at `distance` from the wall.
    pub(super) fn size_at(&self, distance: f64) -> f64 {
        let distance = distance.max(0.0);
        if distance <= self.thickness_m {
            self.first_m + self.slope * distance
        } else {
            self.outer_m + self.outer_slope * (distance - self.thickness_m)
        }
    }

    /// Largest distance at which the law is no coarser than `length`.
    pub(super) fn reach(&self, length: f64) -> f64 {
        if length <= self.first_m {
            return 0.0;
        }
        if length <= self.outer_m && self.slope > 0.0 {
            return (length - self.first_m) / self.slope;
        }
        if self.outer_slope > 0.0 {
            self.thickness_m + (length.max(self.outer_m) - self.outer_m) / self.outer_slope
        } else {
            f64::INFINITY
        }
    }
}

impl ResolvedMetricField {
    /// The wall layer on `face`, if the request carries one.
    pub(super) fn wall_layer(&self, face: &PersistentEntityId) -> Option<&MetricWallLayer> {
        self.request
            .wall_layers
            .binary_search_by(|layer| layer.entity_id.cmp(face))
            .ok()
            .map(|index| &self.request.wall_layers[index])
    }

    /// True when the request carries wall layers.
    pub fn has_wall_layers(&self) -> bool {
        !self.request.wall_layers.is_empty()
    }

    /// `metric` intersected with the wall sizing of every wall face in `incident_entities`.
    pub(super) fn intersect_wall_faces(
        &self,
        mut metric: MetricTensor3,
        incident_entities: &BTreeSet<PersistentEntityId>,
        sources: &mut BTreeMap<u8, MetricSourceKind>,
        applied: &mut u32,
    ) -> Result<MetricTensor3, MetricContractError> {
        if self.request.wall_layers.is_empty() {
            return Ok(metric);
        }
        for entity in incident_entities {
            let Some(layer) = self.wall_layer(entity) else {
                continue;
            };
            let wall = MetricTensor3::isotropic_length_m(layer.first_edge_length_m())?;
            metric = intersection::intersect(metric, wall)?;
            sources.insert(
                MetricSourceKind::Face.canonical_rank(),
                MetricSourceKind::Face,
            );
            *applied = applied.saturating_add(1);
        }
        Ok(metric)
    }

    /// `metric` at `point_m` intersected with the wall-layer sources `walls` graded to it. A
    /// boundary node off the wall (an inlet face meeting a layered wall) takes the layers'
    /// sizing this way without the other faces' graded sizing.
    pub fn evaluate_wall_layers(
        &self,
        metric: MetricTensor3,
        walls: &[SurfaceMetricSource],
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        self.grade_surfaces(metric, walls, point_m)
    }

    /// The wall layer of `face` graded from the face's realized triangles, or `None` when the
    /// face has no wall layer or no triangles.
    pub fn wall_layer_source(
        &self,
        face: &PersistentEntityId,
        triangles: Vec<[[f64; 3]; 3]>,
    ) -> Result<Option<SurfaceMetricSource>, MetricContractError> {
        let Some(layer) = self.wall_layer(face) else {
            return Ok(None);
        };
        let law = WallLayerLaw::new(layer, self.request.maximum_grading_ratio);
        let metric = MetricTensor3::isotropic_length_m(law.first_m())?;
        SurfaceMetricSource::graded(metric, Some(law), triangles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(name: &str) -> PersistentEntityId {
        PersistentEntityId::new(PersistentEntityKind::Face, name.to_owned(), Vec::new())
    }

    fn layer(name: &str, first: f64, growth: f64, layers: u32) -> MetricWallLayer {
        MetricWallLayer {
            entity_id: face(name),
            first_height_m: first,
            growth,
            layers,
        }
    }

    #[test]
    fn wall_layers_reject_bad_heights_growth_counts_kinds_and_order() {
        assert!(layer("w", 1.0e-4, 1.2, 8).validate().is_ok());
        for bad in [
            layer("w", 0.0, 1.2, 8),
            layer("w", f64::NAN, 1.2, 8),
            layer("w", 1.0e-4, 0.9, 8),
            layer("w", 1.0e-4, 2.5, 8),
            layer("w", 1.0e-4, 1.2, 0),
            layer("w", 1.0e-4, 1.2, 65),
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        let mut edge = layer("w", 1.0e-4, 1.2, 8);
        edge.entity_id =
            PersistentEntityId::new(PersistentEntityKind::Edge, "e".to_owned(), Vec::new());
        assert!(edge.validate().is_err());
        let ordered = [layer("a", 1.0e-4, 1.2, 4), layer("b", 1.0e-4, 1.2, 4)];
        assert!(validate_wall_layers(&ordered).is_ok());
        assert!(validate_wall_layers(&[ordered[1].clone(), ordered[0].clone()]).is_err());
        assert!(validate_wall_layers(&[ordered[0].clone(), ordered[0].clone()]).is_err());
    }

    #[test]
    fn law_starts_at_the_first_height_and_grows_by_the_layer_ratio() {
        let wall = layer("w", 1.0e-3, 1.25, 5);
        let law = WallLayerLaw::new(&wall, 1.3);
        let c = WALL_CELL_HEIGHT_PER_EDGE_LENGTH;
        assert!((law.size_at(0.0) * c - 1.0e-3).abs() < 1.0e-15);
        // Layer k starts at first * (g^k - 1) / (g - 1) with cells g^k times the first.
        for k in 0..=5 {
            let start = 1.0e-3 * (1.25_f64.powi(k) - 1.0) / 0.25;
            let height = law.size_at(start) * c;
            assert!((height / (1.0e-3 * 1.25_f64.powi(k)) - 1.0).abs() < 1.0e-12);
        }
        // Beyond the layers the request's grading ratio takes over.
        let thickness = wall.thickness_m();
        let outer = law.size_at(thickness);
        assert!((law.size_at(thickness + 0.01) - (outer + 0.3 * 0.01)).abs() < 1.0e-12);
        // Reach inverts the law.
        for length in [law.first_m() * 1.5, outer * 0.99, outer * 4.0] {
            assert!((law.size_at(law.reach(length)) / length - 1.0).abs() < 1.0e-12);
        }
        assert_eq!(law.reach(law.first_m() * 0.5), 0.0);
        // Constant layers keep their height through the layers.
        let flat = WallLayerLaw::new(&layer("w", 1.0e-3, 1.0, 4), 1.3);
        assert_eq!(flat.size_at(3.0e-3), flat.first_m());
        assert!((flat.reach(flat.first_m() * 2.0) - (4.0e-3 + flat.first_m() / 0.3)).abs() < 1e-12);
    }

    #[test]
    fn wall_faces_resolve_to_the_first_size_and_the_volume_grades_by_the_law() {
        let wall = face("wall");
        let request = MetricFieldRequest {
            combination: MetricCombinationRule::MostRestrictiveIntersection,
            global_metric: MetricTensor3::isotropic_length_m(0.01).unwrap(),
            maximum_grading_ratio: 1.3,
            contributions: Vec::new(),
            entity_supports: Vec::new(),
            located_sources: Vec::new(),
            cells_across_gap: None,
            wall_layers: vec![layer("wall", 2.0e-4, 1.2, 6)],
        };
        let field = ResolvedMetricField::new(&request).unwrap();
        assert!(field.uniform_evaluation().unwrap().is_none());
        let first = 2.0e-4 / WALL_CELL_HEIGHT_PER_EDGE_LENGTH;
        let on_wall = field.resolve(&BTreeSet::from([wall.clone()])).unwrap();
        assert!((on_wall.metric.conservative_minimum_length_m().unwrap() - first).abs() < 1e-15);
        assert!(on_wall.active_sources.contains(&MetricSourceKind::Face));
        // The face's own graded source leaves the wall layer to the wall source.
        let baseline = field.resolve(&BTreeSet::new()).unwrap().metric;
        let triangles = vec![[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]];
        assert!(field
            .surface_source(&BTreeSet::from([wall.clone()]), baseline, triangles.clone())
            .unwrap()
            .is_none());
        let source = field
            .wall_layer_source(&wall, triangles.clone())
            .unwrap()
            .unwrap();
        assert!(field
            .wall_layer_source(&face("other"), triangles)
            .unwrap()
            .is_none());
        let law = WallLayerLaw::new(&request.wall_layers[0], 1.3);
        let at = |z: f64| {
            field
                .evaluate_at_with_surfaces(baseline, std::slice::from_ref(&source), [0.2, 0.2, z])
                .unwrap()
                .conservative_minimum_length_m()
                .unwrap()
        };
        for z in [0.0, 1.0e-4, 1.0e-3, 3.0e-3, 6.0e-3] {
            let expected = law.size_at(z).min(0.01);
            assert!((at(z) / expected - 1.0).abs() < 1.0e-9, "{z}: {}", at(z));
        }
        assert!((at(1.0) - 0.01).abs() < 1.0e-12);
    }
}
