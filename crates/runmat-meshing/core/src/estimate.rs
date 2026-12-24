//! Check-time estimate of a tetrahedral solver mesh's size, from the preview measure of its
//! geometry and the mesh settings, before any meshing.
//!
//! Each surface patch owns the material behind it, to half its wall or half the width of its
//! strip. Its size comes from the mesher's own rules: the target size; across and along a wall
//! thinner than the proximity search reaches, [`WallCells`]; across a narrow strip, the strip's
//! width over its cells; and on a curved face the chordal size its curvature allows
//! (`sqrt(8 R d)`, the sagitta bound, for radius `R` and deviation `d`). Empty gaps between
//! surfaces add nothing, because the mesher sizes only gaps filled with material.
//!
//! The boundary facets are the patch areas over the area of one triangle of that size. A wall
//! that one layer of cells spans holds a fixed number of tetrahedra per facet; elsewhere the
//! tetrahedra are the column's volume over one tetrahedron, with the size growing inward from
//! the surface, plus a share per boundary facet. The vertices follow from both.
//!
//! The constants are fitted to linear meshes of 14 parts from the production mesher. Checked
//! against 87 meshes, with target sizes a factor of 4 apart and deviations a factor of 5 apart,
//! the estimate is between 0.10 and 1.8 times the real tetrahedra, with a median of 0.82; two
//! thirds are within a factor of 2. Plates, bars and tubes are closest. Parts with many short
//! edges (a bracket with ribs, a lofted arm with a hinge, a cold plate with a channel) are
//! underestimated, by up to 10 times at coarse targets, because the preview measure carries no
//! edge lengths. An estimate that fits is therefore not a promise: execution admits the real
//! mesh again. Size controls on named regions are not modelled.
use runmat_geometry_core::{PreviewMeasure, PreviewSurfacePatch};

use runmat_meshing_size::metric::{MetricFieldRequest, WallCells};

use crate::{ElementOrder, MeshingRequestSettings};

/// The mesher's mean tetrahedron edge as a fraction of the local size bound.
const VOLUME_EDGE_FRACTION: f64 = 0.657;
/// The mesher's mean boundary-triangle edge as a fraction of the local size bound.
const SURFACE_EDGE_FRACTION: f64 = 0.611;
/// The chordal size on a face of radius `R` at deviation `d` is `sqrt(CHORDAL * R * d)`.
const CHORDAL: f64 = 8.0;
/// Size growth per unit distance per unit of grading above one.
const GRADING_GROWTH: f64 = 0.1;
/// Tetrahedra beyond the graded volume per boundary facet.
const TETRAHEDRA_PER_FACET: f64 = 1.22;
/// Tetrahedra per boundary facet and layer in a wall its layers of cells span.
const WALL_TETRAHEDRA_PER_FACET: f64 = 2.73;
/// Tetrahedra per interior vertex and vertices per boundary facet (fitted, within 0.3%).
const TETRAHEDRA_PER_INTERIOR_VERTEX: f64 = 6.4;
const VERTICES_PER_BOUNDARY_FACET: f64 = 0.26;

/// Counts of a tetrahedral solid mesh. With the element order they fix the node count and the
/// node adjacency through Euler's relation for one solid ball (V - E + F - T = 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolidMeshCounts {
    pub vertices: u64,
    pub tetrahedra: u64,
    pub boundary_facets: u64,
    pub order: ElementOrder,
}

impl SolidMeshCounts {
    /// Unique tetrahedron edges.
    pub fn edges(&self) -> u64 {
        (self.vertices + self.tetrahedra + self.boundary_facets / 2).saturating_sub(1)
    }

    /// Unique triangular faces, interior and boundary.
    pub fn faces(&self) -> u64 {
        2 * self.tetrahedra + self.boundary_facets / 2
    }

    /// Mesh nodes: the vertices, plus one midside node per edge for quadratic tetrahedra.
    pub fn nodes(&self) -> u64 {
        match self.order {
            ElementOrder::Tet4 => self.vertices,
            ElementOrder::Tet10 => self.vertices + self.edges(),
        }
    }

    /// Nodes of one element.
    pub fn nodes_per_element(&self) -> u64 {
        match self.order {
            ElementOrder::Tet4 => 4,
            ElementOrder::Tet10 => 10,
        }
    }

    /// Unordered pairs of distinct nodes that share an element: the off-diagonal blocks of one
    /// triangle of the stiffness matrix. A quadratic tetrahedron's 45 pairs are 3 per edge (its
    /// corners and midside), 6 per face beyond its edges, and 3 between opposite midsides.
    pub fn node_pairs(&self) -> u64 {
        match self.order {
            ElementOrder::Tet4 => self.edges(),
            ElementOrder::Tet10 => 3 * self.edges() + 6 * self.faces() + 3 * self.tetrahedra,
        }
    }
}

/// The mesh setting or geometry that sets the size of most of an estimated mesh's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshSizeDriver {
    /// `target_size`.
    TargetSize,
    /// `maximum_deviation`, on curved faces.
    MaximumDeviation,
    /// The thickness of thin walls and strips, whatever the target size asks for.
    WallThickness,
}

/// The estimated solid mesh of a geometry under one set of mesh settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSizeEstimate {
    pub counts: SolidMeshCounts,
    pub driver: MeshSizeDriver,
}

/// Estimates the solid mesh the settings make of the measured geometry. `None` when the
/// settings carry no positive target size or deviation.
pub fn estimate_solid_mesh_size(
    measure: &PreviewMeasure,
    settings: &MeshingRequestSettings,
) -> Option<MeshSizeEstimate> {
    let target = settings.target_edge_length_m.canonical_value();
    let deviation = settings.maximum_chordal_deviation_m.canonical_value();
    if !(target.is_finite() && target > 0.0 && deviation.is_finite() && deviation > 0.0) {
        return None;
    }
    let cells = WallCells::new(settings.cells_across_gap);
    let layers = f64::from(cells.between_faces);
    // Proximity sizing measures walls and strips up to this thickness.
    let reach = target
        * f64::from(
            settings
                .cells_across_gap
                .unwrap_or(MetricFieldRequest::DEFAULT_CELLS_ACROSS_GAP),
        );
    let growth = GRADING_GROWTH * (settings.maximum_grading_ratio - 1.0).max(0.05);
    // Each patch owns the material behind it to half its wall, or half its strip's width: the
    // material behind the rim of a plate belongs to the plate's faces. Scale the columns so
    // they fill exactly the enclosed volume (corners and open rays make the raw sum differ).
    let fallback_depth = measure.volume_m3 / measure.area_m2;
    let depth = |patch: &PreviewSurfacePatch| {
        patch
            .thickness_m
            .map_or(fallback_depth, |t| t / 2.0)
            .min(patch.width_m.map_or(f64::INFINITY, |w| w / 2.0))
    };
    let raw: f64 = measure.patches.iter().map(|p| p.area_m2 * depth(p)).sum();
    if !(raw.is_finite() && raw > 0.0) {
        return None;
    }
    let fill = measure.volume_m3 / raw;
    let tetrahedron = VOLUME_EDGE_FRACTION.powi(3) / (6.0 * std::f64::consts::SQRT_2);
    let triangle = 3.0_f64.sqrt() / 4.0 * SURFACE_EDGE_FRACTION.powi(2);
    let (mut tetrahedra, mut facets) = (0.0, 0.0);
    // Tetrahedra whose size each driver sets, in the order of `MeshSizeDriver`.
    let mut driven = [0.0; 3];
    for patch in &measure.patches {
        let wall = patch.face_thickness_m.filter(|t| *t < reach);
        let strip = patch.width_m.filter(|w| *w < reach);
        let along = wall.map_or(target, |t| target.min(cells.across_m(t)));
        let across = wall.map_or(target, |t| target.min(cells.across_m(t)));
        let lateral = strip.map_or(along, |w| along.min(w / f64::from(cells.between_edges)));
        let chord = patch.radius_m.map_or(f64::INFINITY, |radius| {
            (CHORDAL * radius * deviation).sqrt()
        });
        let (first, second) = (lateral.min(chord), along.min(chord));
        let patch_facets = patch.area_m2 / (triangle * first * second);
        let patch_tetrahedra = if wall.is_some_and(|t| cells.across_m(t) < target) {
            WALL_TETRAHEDRA_PER_FACET * layers * patch_facets
        } else {
            let surface = (first * second * across.min(first)).cbrt();
            let interior = (across * along * lateral).cbrt();
            patch.area_m2 * graded_inverse_cube(surface, interior, growth, depth(patch) * fill)
                / tetrahedron
                + TETRAHEDRA_PER_FACET * patch_facets
        };
        facets += patch_facets;
        tetrahedra += patch_tetrahedra;
        let driver = if chord < lateral {
            MeshSizeDriver::MaximumDeviation
        } else if along.min(lateral) < target {
            MeshSizeDriver::WallThickness
        } else {
            MeshSizeDriver::TargetSize
        };
        driven[driver as usize] += patch_tetrahedra;
    }
    let driver = [
        MeshSizeDriver::MaximumDeviation,
        MeshSizeDriver::WallThickness,
    ]
    .into_iter()
    .fold(MeshSizeDriver::TargetSize, |largest, driver| {
        if driven[driver as usize] > driven[largest as usize] {
            driver
        } else {
            largest
        }
    });
    let tetrahedra: f64 = tetrahedra.ceil();
    let facets: f64 = facets.ceil();
    let vertices =
        (tetrahedra / TETRAHEDRA_PER_INTERIOR_VERTEX + facets * VERTICES_PER_BOUNDARY_FACET).ceil();
    let count = |value: f64| (value.is_finite() && value < 9.0e15).then_some(value as u64);
    Some(MeshSizeEstimate {
        counts: SolidMeshCounts {
            vertices: count(vertices)?.max(4),
            tetrahedra: count(tetrahedra)?.max(1),
            boundary_facets: count(facets)?.max(4),
            order: settings.element_order,
        },
        driver,
    })
}

/// The integral of `s(x)^-3` over `0..depth`, where the size `s` grows from `surface` by
/// `growth` per unit distance until it reaches `interior`.
fn graded_inverse_cube(surface: f64, interior: f64, growth: f64, depth: f64) -> f64 {
    let graded = ((interior - surface) / growth).max(0.0);
    let reach = graded.min(depth);
    let end = surface + growth * reach;
    let ramp = (surface.powi(-2) - end.powi(-2)) / (2.0 * growth);
    ramp + (depth - reach).max(0.0) / interior.powi(3)
}

#[cfg(test)]
#[path = "estimate_tests.rs"]
mod tests;
