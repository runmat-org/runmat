//! The 2D grid drawn under an axes' data: major and minor lines (log, polar and explicit
//! ticks included), and the direct uniforms that map the axes' limits to the viewport.

use super::*;
use crate::plots::line::LineStyle;

/// Carry distance in screen pixels so that dashes stay fixed when zooming or
/// changing to log axes. A negative second UV tags a patterned grid stroke.
/// This keeps two vertices per line even with densely spaced explicit ticks.
pub(super) fn style_major_grid(
    vertices: &mut [Vertex],
    style: LineStyle,
    size: (u32, u32),
    polar_radius: Option<f64>,
) {
    let code = style.style_code();
    if code <= 0 {
        return;
    }
    let (w, h) = (size.0 as f32, size.1 as f32);
    let mut previous = None;
    let mut offset = 0.;
    for pair in vertices.chunks_exact_mut(2) {
        let a = pair[0].position;
        let b = pair[1].position;
        let length = if let Some(radius) = polar_radius {
            if previous != Some(a) {
                offset = 0.;
            }
            previous = Some(b);
            ((b[0] - a[0]) * w).hypot((b[1] - a[1]) * h) / (2. * radius as f32)
        } else if a[0] == b[0] {
            h
        } else {
            w
        };
        pair[0].tex_coords = [offset, -(code as f32)];
        pair[1].tex_coords = [offset + length, -(code as f32)];
        if polar_radius.is_some() {
            offset += length;
        }
    }
}

impl PlotRenderer {
    /// Two triangles covering the axes' 2D view bounds in the axes `Color`.
    /// A UIAxes with Color unset fills with the theme background, so it is
    /// opaque over whatever lies under it; other axes with Color unset, and
    /// Color 'none', draw no fill.
    pub(super) fn axes_background_buffer(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        axes_index: usize,
    ) -> Option<wgpu::Buffer> {
        let ui = self
            .last_figure
            .as_ref()
            .and_then(|figure| figure.axes_metadata(axes_index))
            .is_some_and(|meta| meta.presentation == crate::plots::figure::AxesPresentation::Ui);
        let color = match self.overlay_ruler_style_for_axes(axes_index).color {
            Some(color) => Some(color).filter(|color| color[3] > 0.0)?,
            None if ui => self.theme.build_theme().get_background_color().to_array(),
            None => return None,
        };
        let (l, r, b, t) = self.view_bounds_for_axes(axes_index)?;
        let color = Vec4::from_array(color);
        let corner = |x: f64, y: f64| Vertex::new(Vec3::new(x as f32, y as f32, 0.0), color);
        let vertices = [
            corner(l, b),
            corner(r, b),
            corner(r, t),
            corner(l, b),
            corner(r, t),
            corner(l, t),
        ];
        self.wgpu_renderer.ensure_direct_triangle_pipeline(emission);
        Some(self.wgpu_renderer.create_vertex_buffer(emission, &vertices))
    }

    /// The 2D grid's line vertices in a GPU buffer, when the axes shows a grid and has view
    /// bounds; `None` draws no grid.
    pub(super) fn grid_2d_buffer(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        axes_index: usize,
        (sw, sh): (u32, u32),
        log_flags: [u32; 2],
    ) -> Option<wgpu::Buffer> {
        let style = self
            .overlay_ruler_style_for_axes(axes_index)
            .grid_line_style
            .unwrap_or_default();
        let show_major_grid =
            self.overlay_show_grid_for_axes(axes_index) && style != LineStyle::None;
        let show_minor_grid = self.overlay_show_minor_grid_for_axes(axes_index);
        let [show_x, show_y, _] = self
            .last_figure
            .as_ref()
            .and_then(|f| f.axes_metadata(axes_index))
            .map(|m| m.major_grid_directions())
            .unwrap_or([show_major_grid; 3]);
        if !(show_major_grid || show_minor_grid) {
            return None;
        }
        let mut grid_vb_opt: Option<wgpu::Buffer> = None;
        if let Some((mut l, mut r, mut b, mut t)) = self.view_bounds_for_axes(axes_index) {
            if self.overlay_axes_kind_for_axes(axes_index) == AxesKind::Polar {
                let radius = l.abs().max(r.abs()).max(b.abs()).max(t.abs()).max(1e-6);
                l = -radius;
                r = radius;
                b = -radius;
                t = radius;
            }
            // Reflect output coordinates after log mapping; limits stay ordered.
            let (ndc_min, ndc_max) = self.direct_ndc_endpoints_for_axes(axes_index);
            // Update direct uniforms mapping for viewport
            self.wgpu_renderer.update_direct_uniforms_for_axes(
                emission,
                axes_index,
                DirectUniforms::new(
                    [l as f32, b as f32],
                    [r as f32, t as f32],
                    ndc_min,
                    ndc_max,
                    [sw.max(1) as f32, sh.max(1) as f32],
                    log_flags,
                ),
            );
            self.wgpu_renderer.ensure_direct_line_pipeline(emission);

            let x_range = (r - l).max(1e-6);
            let y_range = (t - b).max(1e-6);
            let x_step = plot_utils::calculate_tick_interval(x_range);
            let y_step = plot_utils::calculate_tick_interval(y_range);
            let mut grid_vertices: Vec<Vertex> = Vec::new();
            // Custom ticks (xticks/yticks) set where the overlay draws tick labels, so major
            // grid lines must use the same values; the evenly spaced minor grid is skipped.
            let explicit_x_ticks = self.overlay_x_ticks_for_axes(axes_index);
            let explicit_y_ticks = self.overlay_y_ticks_for_axes(axes_index);
            // Log axes are labeled at whole decades; the grid follows those, with minor
            // lines at 2..9 times each decade. Even spacing in data units would bunch up.
            let (x_log, y_log) = (log_flags[0] != 0, log_flags[1] != 0);
            let log_major_x =
                (x_log && explicit_x_ticks.is_none()).then(|| Self::log_grid_values(l, r, false));
            let log_major_y =
                (y_log && explicit_y_ticks.is_none()).then(|| Self::log_grid_values(b, t, false));
            let explicit_x_ticks = explicit_x_ticks.or(log_major_x);
            let explicit_y_ticks = explicit_y_ticks.or(log_major_y);
            let g = 80.0_f32 / 255.0_f32;
            let major_col = Vec4::new(g, g, g, 1.0);
            let minor_col = Vec4::new(g, g, g, 0.42);
            if self.overlay_axes_kind_for_axes(axes_index) == AxesKind::Polar {
                let radius = l.abs().max(r.abs()).max(b.abs()).max(t.abs()).max(1e-6);
                let step = plot_utils::calculate_tick_interval(radius);
                let start = Self::push_polar_grid_lines(
                    &mut grid_vertices,
                    radius,
                    step,
                    show_major_grid,
                    show_minor_grid,
                    major_col,
                    minor_col,
                );
                style_major_grid(&mut grid_vertices[start..], style, (sw, sh), Some(radius));
            } else {
                if show_minor_grid && x_log {
                    Self::push_vertical_grid_lines_at(
                        &mut grid_vertices,
                        &Self::log_grid_values(l, r, true),
                        (l, r),
                        (b, t),
                        minor_col,
                    );
                } else if show_minor_grid
                    && explicit_x_ticks.is_none()
                    && x_step.is_finite()
                    && x_step > 0.0
                {
                    let minor_step = (x_step / 5.0).max(f64::EPSILON);
                    Self::push_vertical_grid_lines(
                        &mut grid_vertices,
                        (l, r),
                        (b, t),
                        minor_step,
                        minor_col,
                        Some((x_step, minor_step * 0.25)),
                    );
                }
                if show_minor_grid && y_log {
                    Self::push_horizontal_grid_lines_at(
                        &mut grid_vertices,
                        &Self::log_grid_values(b, t, true),
                        (b, t),
                        (l, r),
                        minor_col,
                    );
                } else if show_minor_grid
                    && explicit_y_ticks.is_none()
                    && y_step.is_finite()
                    && y_step > 0.0
                {
                    let minor_step = (y_step / 5.0).max(f64::EPSILON);
                    Self::push_horizontal_grid_lines(
                        &mut grid_vertices,
                        (b, t),
                        (l, r),
                        minor_step,
                        minor_col,
                        Some((y_step, minor_step * 0.25)),
                    );
                }
                let start = grid_vertices.len();
                if let (true, Some(ticks)) = (show_major_grid && show_x, explicit_x_ticks.as_ref())
                {
                    Self::push_vertical_grid_lines_at(
                        &mut grid_vertices,
                        ticks,
                        (l, r),
                        (b, t),
                        major_col,
                    );
                } else if show_major_grid && show_x && x_step.is_finite() && x_step > 0.0 {
                    Self::push_vertical_grid_lines(
                        &mut grid_vertices,
                        (l, r),
                        (b, t),
                        x_step,
                        major_col,
                        None,
                    );
                }
                if let (true, Some(ticks)) = (show_major_grid && show_y, explicit_y_ticks.as_ref())
                {
                    Self::push_horizontal_grid_lines_at(
                        &mut grid_vertices,
                        ticks,
                        (b, t),
                        (l, r),
                        major_col,
                    );
                } else if show_major_grid && show_y && y_step.is_finite() && y_step > 0.0 {
                    Self::push_horizontal_grid_lines(
                        &mut grid_vertices,
                        (b, t),
                        (l, r),
                        y_step,
                        major_col,
                        None,
                    );
                }
                style_major_grid(&mut grid_vertices[start..], style, (sw, sh), None);
            }
            if !grid_vertices.is_empty() {
                grid_vb_opt = Some(
                    self.wgpu_renderer
                        .create_vertex_buffer(emission, &grid_vertices),
                );
            }
        }
        grid_vb_opt
    }
}
