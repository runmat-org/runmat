//! Stairs (step) plot implementation

use crate::context::shared_wgpu_context;
use crate::core::{
    AlphaMode, BoundingBox, DrawCall, GpuVertexBuffer, Material, PipelineType, RenderData, Vertex,
};
use crate::gpu::stairs::StairsGpuInputs;
use crate::gpu::util::readback_scalar_buffer_f64;
use crate::core::vertex_utils;
use crate::plots::line::{LineMarkerAppearance, LineStyle};
use crate::plots::stroke;
use crate::plots::NumericPlotData;
use glam::{Vec3, Vec4};

#[derive(Debug, Clone)]
pub struct StairsPlot {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub x_source: Option<NumericPlotData>,
    pub y_source: Option<NumericPlotData>,
    pub color: Vec4,
    pub line_width: f32,
    /// LineStyle: dashes are measured in pixels on axes.
    pub line_style: LineStyle,
    pub label: Option<String>,
    pub visible: bool,
    vertices: Option<Vec<Vertex>>,
    bounds: Option<BoundingBox>,
    dirty: bool,
    gpu_vertices: Option<GpuVertexBuffer>,
    gpu_vertex_count: Option<usize>,
    gpu_bounds: Option<BoundingBox>,
    gpu_inputs: Option<StairsGpuInputs>,
    marker: Option<LineMarkerAppearance>,
    marker_vertices: Option<Vec<Vertex>>,
    marker_gpu_vertices: Option<GpuVertexBuffer>,
    marker_dirty: bool,
}

impl StairsPlot {
    pub async fn export_scene_xy_data(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        if !self.x.is_empty() && self.x.len() == self.y.len() {
            return Ok((self.x.clone(), self.y.clone()));
        }
        if !self.x.is_empty() || !self.y.is_empty() {
            return Err(format!(
                "stairs plot has partial CPU source data: x has {} values, y has {} values",
                self.x.len(),
                self.y.len()
            ));
        }

        if let Some(inputs) = &self.gpu_inputs {
            let context = shared_wgpu_context().ok_or_else(|| {
                "stairs plot has GPU source data but no shared WGPU context is installed"
                    .to_string()
            })?;
            let len = inputs.len as usize;
            let x =
                readback_scalar_buffer_f64(&context.access, &inputs.x_buffer, len, inputs.scalar)
                    .await?;
            let y =
                readback_scalar_buffer_f64(&context.access, &inputs.y_buffer, len, inputs.scalar)
                    .await?;
            return Ok((x, y));
        }

        if self.gpu_vertices.is_some() {
            return Err(
                "stairs plot has GPU render vertices but no exportable source data".to_string(),
            );
        }

        Ok((Vec::new(), Vec::new()))
    }

    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, String> {
        if x.len() != y.len() || x.is_empty() {
            return Err("stairs: X and Y must be same non-zero length".to_string());
        }
        let x_source = NumericPlotData::from_f64(x.clone(), vec![1, x.len()])?;
        let y_source = NumericPlotData::from_f64(y.clone(), vec![1, y.len()])?;
        Ok(Self {
            x,
            y,
            x_source: Some(x_source),
            y_source: Some(y_source),
            color: Vec4::new(0.0, 0.5, 1.0, 1.0),
            line_width: 1.0,
            line_style: LineStyle::Solid,
            label: None,
            visible: true,
            vertices: None,
            bounds: None,
            dirty: true,
            gpu_vertices: None,
            gpu_vertex_count: None,
            gpu_bounds: None,
            gpu_inputs: None,
            marker: None,
            marker_vertices: None,
            marker_gpu_vertices: None,
            marker_dirty: true,
        })
    }

    pub fn new_with_source(
        x_source: NumericPlotData,
        y_source: NumericPlotData,
    ) -> Result<Self, String> {
        if x_source.len() != y_source.len() || x_source.is_empty() {
            return Err("stairs: X and Y must be same non-zero length".to_string());
        }
        let x = x_source.materialize_f64();
        let y = y_source.materialize_f64();
        let mut plot = Self::new(x, y)?;
        plot.x_source = Some(x_source);
        plot.y_source = Some(y_source);
        Ok(plot)
    }

    /// Build a stairs plot backed directly by a GPU vertex buffer.
    pub fn from_gpu_buffer(
        color: Vec4,
        buffer: GpuVertexBuffer,
        vertex_count: usize,
        bounds: BoundingBox,
    ) -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            x_source: None,
            y_source: None,
            color,
            line_width: 1.0,
            line_style: LineStyle::Solid,
            label: None,
            visible: true,
            vertices: None,
            bounds: None,
            dirty: false,
            gpu_vertices: Some(buffer),
            gpu_vertex_count: Some(vertex_count),
            gpu_bounds: Some(bounds),
            gpu_inputs: None,
            marker: None,
            marker_vertices: None,
            marker_gpu_vertices: None,
            marker_dirty: true,
        }
    }

    pub fn with_style(mut self, color: Vec4, line_width: f32) -> Self {
        self.color = color;
        self.line_width = line_width.max(0.5);
        self.dirty = true;
        self.marker_dirty = true;
        self.drop_gpu_render_cache();
        self
    }

    /// Set LineStyle ('-', '--', ':', '-.', 'none').
    pub fn set_line_style(&mut self, style: LineStyle) {
        if self.line_style != style {
            self.line_style = style;
            self.dirty = true;
            self.drop_gpu_render_cache();
        }
    }

    /// The step outline as one polyline per unbroken run of finite points:
    /// each step runs across at the old level, then up or down.
    fn step_runs(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let mut runs = Vec::new();
        let mut current: (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        for i in 0..self.x.len() {
            let (x, y) = (self.x[i], self.y[i]);
            if !x.is_finite() || !y.is_finite() {
                if current.0.len() >= 2 {
                    runs.push(std::mem::take(&mut current));
                }
                current = (Vec::new(), Vec::new());
                continue;
            }
            if let Some(&previous) = current.1.last() {
                current.0.push(x);
                current.1.push(previous);
            }
            current.0.push(x);
            current.1.push(y);
        }
        if current.0.len() >= 2 {
            runs.push(current);
        }
        runs
    }

    /// Dashed, dotted or dash-dot steps in pixel space, mapped back to data.
    fn styled_pixel_vertices(&self, map: &stroke::PixelMap, width_px: f32) -> Vec<Vertex> {
        let mut vertices = Vec::new();
        for (xs, ys) in self.step_runs() {
            let mut x_px = Vec::with_capacity(xs.len());
            let mut y_px = Vec::with_capacity(ys.len());
            for (&x, &y) in xs.iter().zip(&ys) {
                if let Some([px, py]) = map.to_px(x, y) {
                    x_px.push(px);
                    y_px.push(py);
                }
            }
            if x_px.len() >= 2 {
                vertices.extend(vertex_utils::create_thick_polyline_dashed_px(
                    &x_px,
                    &y_px,
                    self.color,
                    width_px,
                    self.line_style,
                ));
            }
        }
        for vertex in &mut vertices {
            vertex.position = map.data_at_px(vertex.position);
        }
        vertices
    }

    pub fn with_gpu_source_inputs(mut self, inputs: StairsGpuInputs) -> Self {
        self.gpu_inputs = Some(inputs);
        self
    }
    pub fn with_label<S: Into<String>>(mut self, label: S) -> Self {
        self.label = Some(label.into());
        self
    }
    pub fn set_visible(&mut self, v: bool) {
        self.visible = v;
    }

    pub fn set_marker(&mut self, marker: Option<LineMarkerAppearance>) {
        self.marker = marker;
        self.marker_dirty = true;
        if self.marker.is_none() {
            self.marker_vertices = None;
            self.marker_gpu_vertices = None;
        }
    }

    pub fn set_marker_gpu_vertices(&mut self, buffer: Option<GpuVertexBuffer>) {
        let has_gpu = buffer.is_some();
        self.marker_gpu_vertices = buffer;
        if has_gpu {
            self.marker_vertices = None;
        }
    }

    fn drop_gpu_render_cache(&mut self) {
        self.gpu_vertices = None;
        self.gpu_vertex_count = None;
        self.gpu_bounds = None;
        self.marker_gpu_vertices = None;
    }
    pub fn generate_vertices(&mut self) -> &Vec<Vertex> {
        if self.gpu_vertices.is_some() {
            if self.vertices.is_none() {
                self.vertices = Some(Vec::new());
            }
            return self.vertices.as_ref().unwrap();
        }
        if (self.dirty || self.vertices.is_none()) && self.line_style != LineStyle::Solid {
            // Without a viewport, dashes are measured in data units.
            let mut verts = Vec::new();
            if self.line_style != LineStyle::None {
                for (xs, ys) in self.step_runs() {
                    verts.extend(vertex_utils::create_line_plot_dashed(
                        &xs,
                        &ys,
                        self.color,
                        self.line_style,
                    ));
                }
            }
            self.vertices = Some(verts);
            self.dirty = false;
        }
        if self.dirty || self.vertices.is_none() {
            let mut verts = Vec::new();
            for i in 0..self.x.len().saturating_sub(1) {
                let x0 = self.x[i] as f32;
                let y0 = self.y[i] as f32;
                let x1 = self.x[i + 1] as f32;
                let y1 = self.y[i + 1] as f32;
                if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                    continue;
                }
                // Horizontal segment
                verts.push(Vertex::new(Vec3::new(x0, y0, 0.0), self.color));
                verts.push(Vertex::new(Vec3::new(x1, y0, 0.0), self.color));
                // Vertical jump
                verts.push(Vertex::new(Vec3::new(x1, y0, 0.0), self.color));
                verts.push(Vertex::new(Vec3::new(x1, y1, 0.0), self.color));
            }
            self.vertices = Some(verts);
            self.dirty = false;
        }
        self.vertices.as_ref().unwrap()
    }
    pub fn bounds(&mut self) -> BoundingBox {
        if let Some(bounds) = self.gpu_bounds {
            return bounds;
        }
        if self.dirty || self.bounds.is_none() {
            let mut min = Vec3::new(f32::INFINITY, f32::INFINITY, 0.0);
            let mut max = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0);
            for (&x, &y) in self.x.iter().zip(self.y.iter()) {
                let (x, y) = (x as f32, y as f32);
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                min.x = min.x.min(x);
                max.x = max.x.max(x);
                min.y = min.y.min(y);
                max.y = max.y.max(y);
            }
            if !min.x.is_finite() {
                min = Vec3::ZERO;
                max = Vec3::ZERO;
            }
            self.bounds = Some(BoundingBox::new(min, max));
        }
        self.bounds.unwrap()
    }
    pub fn render_data(&mut self) -> RenderData {
        let using_gpu = self.gpu_vertices.is_some();
        let bounds = self.bounds();
        let (vertices, vertex_count, gpu_vertices) = if using_gpu {
            (
                Vec::new(),
                self.gpu_vertex_count.unwrap_or(0),
                self.gpu_vertices.clone(),
            )
        } else {
            let verts = self.generate_vertices().clone();
            let count = verts.len();
            (verts, count, None)
        };
        let material = Material {
            albedo: self.color,
            ..Default::default()
        };
        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count,
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };
        RenderData {
            pipeline_type: PipelineType::Lines,
            vertices,
            indices: None,
            gpu_vertices,
            bounds: Some(bounds),
            material,
            draw_calls: vec![draw_call],
            image: None,
        }
    }

    pub fn render_data_with_viewport(&mut self, viewport_px: Option<(u32, u32)>) -> RenderData {
        self.render_data_on_axes(viewport_px, None, (false, false))
    }

    /// Render data sized in pixels for axes with the given visible bounds and log scales.
    pub fn render_data_on_axes(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        view_bounds: Option<(f64, f64, f64, f64)>,
        log_axes: (bool, bool),
    ) -> RenderData {
        if self.gpu_vertices.is_some() {
            return self.render_data();
        }

        let bounds = self.bounds();
        let thick = self.line_width > 1.0;
        let styled = self.line_style != LineStyle::Solid;
        let (vertices, pipeline_type) = match viewport_px {
            // Dash lengths are in pixels: build the pattern in pixel space.
            Some(viewport_px) if styled => {
                let map = stroke::PixelMap::new(
                    stroke::stroke_bounds(bounds, view_bounds),
                    viewport_px,
                    log_axes,
                    &self.x,
                    &self.y,
                );
                let vertices = if self.line_style == LineStyle::None {
                    Vec::new()
                } else {
                    self.styled_pixel_vertices(&map, self.line_width.max(1.0))
                };
                (vertices, PipelineType::Triangles)
            }
            // Widths are in pixels and log axes are nonlinear, so build in pixel space.
            Some(viewport_px) if thick || log_axes != (false, false) => {
                let map = stroke::PixelMap::new(
                    stroke::stroke_bounds(bounds, view_bounds),
                    viewport_px,
                    log_axes,
                    &self.x,
                    &self.y,
                );
                let pairs = self.generate_vertices().clone();
                let segments = stroke::pixel_segments_from_pairs(&map, &pairs, false);
                stroke::segment_geometry(&map, &segments, self.line_width.max(0.1))
            }
            None if thick => return self.render_data(),
            _ => (self.generate_vertices().clone(), PipelineType::Lines),
        };
        let vertex_count = vertices.len();
        let material = Material {
            albedo: self.color,
            roughness: self.line_width.max(0.0),
            ..Default::default()
        };
        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count,
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };
        RenderData {
            pipeline_type,
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: Some(bounds),
            material,
            draw_calls: vec![draw_call],
            image: None,
        }
    }

    pub fn marker_render_data(&mut self) -> Option<RenderData> {
        let marker = self.marker.clone()?;
        if let Some(gpu_vertices) = self.marker_gpu_vertices.clone() {
            let vertex_count = gpu_vertices.vertex_count;
            if vertex_count == 0 {
                return None;
            }
            let draw_call = DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: None,
                index_count: None,
                instance_count: 1,
            };
            let material = Self::marker_material(&marker);
            return Some(RenderData {
                pipeline_type: PipelineType::Points,
                vertices: Vec::new(),
                indices: None,
                gpu_vertices: Some(gpu_vertices),
                bounds: None,
                material,
                draw_calls: vec![draw_call],
                image: None,
            });
        }

        let vertices = self.marker_vertices_slice(&marker)?;
        if vertices.is_empty() {
            return None;
        }
        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count: vertices.len(),
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };
        let material = Self::marker_material(&marker);
        Some(RenderData {
            pipeline_type: PipelineType::Points,
            vertices: vertices.to_vec(),
            indices: None,
            gpu_vertices: None,
            bounds: None,
            material,
            draw_calls: vec![draw_call],
            image: None,
        })
    }

    fn marker_material(marker: &LineMarkerAppearance) -> Material {
        let mut material = Material {
            albedo: marker.face_color,
            ..Default::default()
        };
        if !marker.filled {
            material.albedo.w = 0.0;
        }
        material.emissive = marker.edge_color;
        material.roughness = 1.0;
        material.metallic = 0.0;
        material.alpha_mode = AlphaMode::Blend;
        material
    }

    fn marker_vertices_slice(&mut self, marker: &LineMarkerAppearance) -> Option<&[Vertex]> {
        if self.x.len() != self.y.len() || self.x.is_empty() {
            return None;
        }
        if self.marker_vertices.is_none() || self.marker_dirty {
            let mut verts = Vec::with_capacity(self.x.len());
            for (&x, &y) in self.x.iter().zip(self.y.iter()) {
                let mut vertex = Vertex::new(Vec3::new(x as f32, y as f32, 0.0), marker.face_color);
                vertex.normal[2] = marker.size.max(1.0);
                verts.push(vertex);
            }
            self.marker_vertices = Some(verts);
            self.marker_dirty = false;
        }
        self.marker_vertices.as_deref()
    }
    pub fn estimated_memory_usage(&self) -> usize {
        self.vertices
            .as_ref()
            .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = self.label.as_ref().map_or(0, String::capacity);
        for values in [&self.x, &self.y] {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::vec::<f64>(values.capacity())?,
            )?;
        }
        for source in [&self.x_source, &self.y_source].into_iter().flatten() {
            crate::plots::clone_budget::add(&mut total, source.retained_snapshot_bytes()?)?;
        }
        for vertices in [&self.vertices, &self.marker_vertices]
            .into_iter()
            .flatten()
        {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::vec::<Vertex>(vertices.capacity())?,
            )?;
        }
        Some(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thick_stairs_use_viewport_aware_triangles() {
        let mut plot = StairsPlot::new(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5])
            .unwrap()
            .with_style(Vec4::ONE, 2.0);
        let render = plot.render_data_with_viewport(Some((600, 400)));
        assert_eq!(render.pipeline_type, PipelineType::Triangles);
        assert!(!render.vertices.is_empty());
    }

    #[test]
    fn line_styles_break_the_steps_into_dashes() {
        let make = |style| {
            let mut plot = StairsPlot::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 0.5, 1.0])
                .unwrap()
                .with_style(Vec4::ONE, 1.0);
            plot.set_line_style(style);
            plot.render_data_with_viewport(Some((600, 400)))
        };
        let solid = make(LineStyle::Solid);
        assert_eq!(solid.pipeline_type, PipelineType::Lines);
        for style in [LineStyle::Dashed, LineStyle::Dotted, LineStyle::DashDot] {
            let styled = make(style);
            assert_eq!(styled.pipeline_type, PipelineType::Triangles);
            // Several dashes per step: far more than one quad per segment.
            assert!(styled.vertices.len() > 6 * 6, "{style:?}");
        }
        let dashed = make(LineStyle::Dashed).vertices.len();
        let dotted = make(LineStyle::Dotted).vertices.len();
        assert_ne!(dashed, dotted);
        assert!(make(LineStyle::None).vertices.is_empty());
    }
}
