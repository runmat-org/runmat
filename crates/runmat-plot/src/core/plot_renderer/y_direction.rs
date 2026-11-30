//! Shared direction mapping for camera-based data and direct/overlay paths.
use super::*;
use crate::plots::figure::YDirection;

impl PlotRenderer {
    pub fn overlay_y_direction_for_axes(&self, axes_index: usize) -> YDirection {
        self.last_figure
            .as_ref()
            .and_then(|figure| figure.axes_metadata(axes_index))
            .map(|meta| meta.y_direction)
            .unwrap_or_default()
    }

    pub fn overlay_x_direction_for_axes(&self, axes_index: usize) -> YDirection {
        self.overlay_ruler_style_for_axes(axes_index).x_direction
    }

    pub fn overlay_ruler_style_for_axes(
        &self,
        axes_index: usize,
    ) -> crate::plots::figure::AxesRulerStyle {
        self.last_figure
            .as_ref()
            .and_then(|figure| figure.axes_metadata(axes_index))
            .map(|meta| meta.ruler.clone())
            .unwrap_or_default()
    }

    /// Direct-shader NDC endpoints for x and y after both direction flips.
    pub fn direct_ndc_endpoints_for_axes(&self, axes_index: usize) -> ([f32; 2], [f32; 2]) {
        let (x_min, x_max) = self
            .overlay_x_direction_for_axes(axes_index)
            .ndc_endpoints();
        let (y_min, y_max) = self
            .overlay_y_direction_for_axes(axes_index)
            .ndc_endpoints();
        ([x_min, y_min], [x_max, y_max])
    }

    pub fn axes_model_matrix(&self, axes_index: usize) -> Mat4 {
        let direction = self.overlay_y_direction_for_axes(axes_index);
        let x_direction = self.overlay_x_direction_for_axes(axes_index);
        let (x_limits, limits) = if self.axes_has_3d_content(axes_index) {
            self.display_bounds_3d_for_axes(axes_index)
                .map(|bounds| ((bounds.min.x, bounds.max.x), (bounds.min.y, bounds.max.y)))
        } else {
            self.view_bounds_for_axes(axes_index)
                .map(|(l, r, lower, upper)| ((l as f32, r as f32), (lower as f32, upper as f32)))
        }
        .unwrap_or(((0., 1.), (0., 1.)));
        let x_flip = match x_direction {
            YDirection::Normal => Mat4::IDENTITY,
            YDirection::Reverse => {
                Mat4::from_translation(Vec3::new(x_limits.0 + x_limits.1, 0., 0.))
                    * Mat4::from_scale(Vec3::new(-1., 1., 1.))
            }
        };
        x_flip * direction.model_matrix(limits.0, limits.1)
    }
}
