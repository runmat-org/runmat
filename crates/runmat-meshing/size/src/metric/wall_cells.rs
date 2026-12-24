//! The cells proximity sizing puts across a wall or layer of meshed material: `layers` cells of
//! thickness `t = gap / layers`, about as long along the wall as they are thick.
use super::{MetricContractError, MetricFieldRequest, MetricTensor3};

/// Cells across walls and layers for one mesh request. The mesher sizes walls with it, and the
/// check-time mesh estimate counts them with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallCells {
    /// Layers between two boundary edges, across the side strip of a wall.
    pub between_edges: u32,
    /// Layers between two facing faces.
    pub between_faces: u32,
    /// The size along a wall, in layer thicknesses.
    pub length_per_thickness: f64,
}

impl WallCells {
    /// Two cells across a side strip and one between faces, unless `cells_across_gap`
    /// requests a count for both.
    pub fn new(cells_across_gap: Option<u32>) -> Self {
        Self {
            between_edges: cells_across_gap.unwrap_or(MetricFieldRequest::DEFAULT_CELLS_ACROSS_GAP),
            between_faces: cells_across_gap
                .unwrap_or(MetricFieldRequest::DEFAULT_CELLS_ACROSS_FACE_GAP),
            length_per_thickness: std::f64::consts::SQRT_2,
        }
    }

    /// The size across a wall `gap` thick: `sqrt(2) * gap / layers`.
    ///
    /// The volume refines every cell with an edge longer than its size. A cell of a layer
    /// `t = gap / layers` thick spans the layer from a corner on one side to corners on the
    /// other, and those corners lie up to one cell width apart along the faces. For cells about
    /// as wide as the layer is thick, the longest such edge is `sqrt(2) * t`, so that is the
    /// size. Sized `t`, every edge across the layer with any offset along the faces is too long,
    /// and the volume splits the layer again: a 2 mm plate at one layer was meshed with 1.25 mm
    /// cells in about two layers.
    pub fn across_m(&self, gap: f64) -> f64 {
        std::f64::consts::SQRT_2 * gap / f64::from(self.between_faces)
    }

    /// The size along a wall `gap` thick, before the target size applies.
    pub fn along_m(&self, gap: f64) -> f64 {
        self.length_per_thickness * gap / f64::from(self.between_faces)
    }

    /// The sizing of both faces of a wall `gap` thick.
    pub fn wall_metric(&self, gap: f64) -> Result<MetricTensor3, MetricContractError> {
        MetricTensor3::isotropic_length_m(self.across_m(gap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer across a 2 mm plate: 2.83 mm across it, the diagonal of a cell 2 mm thick and
    /// 2 mm wide, so a single layer of cells about as wide as the plate is thick meets the size.
    #[test]
    fn one_layer_across_a_wall_admits_cells_as_wide_as_the_wall() {
        let one = WallCells::new(None);
        assert_eq!((one.between_edges, one.between_faces), (2, 1));
        assert!((one.across_m(0.002) - 0.002 * std::f64::consts::SQRT_2).abs() < 1e-15);
        // n layers: the same cell on a layer of gap / n.
        let three = WallCells::new(Some(3));
        assert_eq!((three.between_edges, three.between_faces), (3, 3));
        assert!((three.across_m(0.003) - 0.001 * std::f64::consts::SQRT_2).abs() < 1e-15);
    }
}
