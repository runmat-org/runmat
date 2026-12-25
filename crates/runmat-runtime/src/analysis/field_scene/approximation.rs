//! What a drawn boundary surface leaves out of the solution.
use super::{cast_position, deform_position, field_magnitude, FieldData};
use crate::analysis::second_side::seen_by;
use crate::analysis::{AnalysisFieldLocation, AnalysisRenderTopology};

/// What a drawn surface leaves out of the solution on the boundary.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SurfaceApproximation {
    /// `full`: every boundary node is drawn where it is. `corners`: each quadratic face is one
    /// triangle through its corners.
    pub detail: &'static str,
    /// Largest distance between a dropped midside node (as drawn, deformation included) and the
    /// midpoint of the drawn edge, in metres.
    pub position_error_m: f64,
    /// Largest difference between the colored value at a dropped midside node and the linear
    /// color drawn there; zero for element fields, absent without a field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_error: Option<f64>,
}

impl SurfaceApproximation {
    pub(super) fn of_dropped(
        detail: crate::analysis::SurfaceDetail,
        topology: &AnalysisRenderTopology,
        dropped: &[[u32; 3]],
        field: Option<&FieldData>,
        deformation: Option<&FieldData>,
        scale: f64,
    ) -> Result<Self, String> {
        let mut approximation = Self {
            detail: match detail {
                crate::analysis::SurfaceDetail::Full => "full",
                crate::analysis::SurfaceDetail::Corners => "corners",
            },
            position_error_m: 0.0,
            value_error: field.map(|_| 0.0),
        };
        let Some(mesh) = topology.meshes.first() else {
            return Ok(approximation);
        };
        // The scene holds the drawn corners only: read the dropped nodes in stored order too.
        let colors = field.filter(|field| field.location == AnalysisFieldLocation::Node);
        let mut nodes = Vec::new();
        for &[a, b, midside] in dropped {
            nodes.extend([a, b, midside].map(|node| node as usize));
        }
        for read in [deformation, colors].into_iter().flatten() {
            read.hold(nodes.clone())?;
        }
        for (edge, &[a, b, midside]) in dropped.iter().enumerate() {
            let drawn = |node: u32| {
                deform_position(
                    cast_position(mesh.vertices[node as usize]),
                    Some(node as usize),
                    deformation,
                    scale,
                )
                .map(|p| p.map(f64::from))
            };
            let (pa, pb, pm) = (drawn(a)?, drawn(b)?, drawn(midside)?);
            let gap = (0..3)
                .map(|axis| (pm[axis] - 0.5 * (pa[axis] + pb[axis])).powi(2))
                .sum::<f64>()
                .sqrt();
            approximation.position_error_m = approximation.position_error_m.max(gap);
            if let Some(field) = colors {
                // A quadratic face drops the midsides of its three edges and is drawn as one
                // triangle, in the same order.
                let on_second_side = mesh
                    .second_side
                    .as_ref()
                    .is_some_and(|side| side.holds_triangle(edge / 3));
                let field = seen_by(field, field.second_side.as_deref(), on_second_side);
                let value = |node: u32| field_magnitude(field, node as usize, 1);
                let error = (value(midside)? - 0.5 * (value(a)? + value(b)?)).abs();
                if let Some(worst) = approximation.value_error.as_mut() {
                    *worst = worst.max(error);
                }
            }
        }
        Ok(approximation)
    }
}
