//! Stem plot implementation.

use crate::context::shared_wgpu_context;
use crate::core::{
    marker_shape_code, AlphaMode, BoundingBox, DrawCall, GpuVertexBuffer, Material, PipelineType,
    RenderData, Vertex,
};
use crate::gpu::stem::StemGpuInputs;
use crate::gpu::util::readback_scalar_buffer_f64;
use crate::plots::line::{LineMarkerAppearance, LineStyle};
use crate::plots::stroke;
use crate::plots::NumericPlotData;
use glam::{Vec3, Vec4};

#[derive(Debug, Clone)]
pub struct StemPlot {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub x_source: Option<NumericPlotData>,
    pub y_source: Option<NumericPlotData>,
    // Retain typed heights independently of the rendering coordinates.
    z: Vec<f64>,
    z_source: Option<NumericPlotData>,
    pub baseline: f64,
    pub color: Vec4,
    pub line_width: f32,
    pub line_style: LineStyle,
    pub baseline_color: Vec4,
    pub baseline_visible: bool,
    pub marker: Option<LineMarkerAppearance>,
    pub label: Option<String>,
    pub visible: bool,
    vertices: Option<Vec<Vertex>>,
    bounds: Option<BoundingBox>,
    dirty: bool,
    gpu_vertices: Option<GpuVertexBuffer>,
    gpu_vertex_count: Option<usize>,
    gpu_bounds: Option<BoundingBox>,
    gpu_inputs: Option<StemGpuInputs>,
    marker_vertices: Option<Vec<Vertex>>,
    marker_gpu_vertices: Option<GpuVertexBuffer>,
    marker_dirty: bool,
}

impl StemPlot {
    pub async fn export_scene_xy_data(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        if !self.x.is_empty() && self.x.len() == self.y.len() {
            return Ok((self.x.clone(), self.y.clone()));
        }
        if !self.x.is_empty() || !self.y.is_empty() {
            return Err(format!(
                "stem plot has partial CPU source data: x has {} values, y has {} values",
                self.x.len(),
                self.y.len()
            ));
        }

        if let Some(inputs) = &self.gpu_inputs {
            let context = shared_wgpu_context().ok_or_else(|| {
                "stem plot has GPU source data but no shared WGPU context is installed".to_string()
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
                "stem plot has GPU render vertices but no exportable source data".to_string(),
            );
        }

        Ok((Vec::new(), Vec::new()))
    }

    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, String> {
        if x.len() != y.len() || x.is_empty() {
            return Err("stem: X and Y must be same non-zero length".to_string());
        }
        let x_source = NumericPlotData::from_f64(x.clone(), vec![1, x.len()])?;
        let y_source = NumericPlotData::from_f64(y.clone(), vec![1, y.len()])?;
        Ok(Self {
            x,
            y,
            x_source: Some(x_source),
            y_source: Some(y_source),
            z: Vec::new(),
            z_source: None,
            baseline: 0.0,
            color: Vec4::new(0.0, 0.447, 0.741, 1.0),
            line_width: 1.0,
            line_style: LineStyle::Solid,
            baseline_color: Vec4::new(0.15, 0.15, 0.15, 1.0),
            baseline_visible: true,
            marker: Some(LineMarkerAppearance {
                kind: crate::plots::scatter::MarkerStyle::Circle,
                size: 6.0,
                edge_color: Vec4::new(0.0, 0.447, 0.741, 1.0),
                face_color: Vec4::new(0.0, 0.447, 0.741, 1.0),
                filled: false,
            }),
            label: None,
            visible: true,
            vertices: None,
            bounds: None,
            dirty: true,
            gpu_vertices: None,
            gpu_vertex_count: None,
            gpu_bounds: None,
            gpu_inputs: None,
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
            return Err("stem: X and Y must be same non-zero length".to_string());
        }
        let x = x_source.materialize_f64();
        let y = y_source.materialize_f64();
        let mut plot = Self::new(x, y)?;
        plot.x_source = Some(x_source);
        plot.y_source = Some(y_source);
        Ok(plot)
    }

    pub fn with_heights(mut self, heights: NumericPlotData) -> Result<Self, String> {
        if heights.is_empty()
            || heights.len() != self.x.len()
            || self
                .x_source
                .as_ref()
                .is_none_or(|x| x.shape() != heights.shape())
            || self
                .y_source
                .as_ref()
                .is_none_or(|y| y.shape() != heights.shape())
        {
            return Err("stem3: X, Y and Z must have the same nonempty shape".into());
        }
        self.z = heights.materialize_f64();
        self.z_source = Some(heights);
        self.invalidate_geometry();
        Ok(self)
    }

    pub fn heights(&self) -> Option<&NumericPlotData> {
        self.z_source.as_ref()
    }

    pub fn set_coordinate(
        &mut self,
        coordinate: usize,
        data: NumericPlotData,
    ) -> Result<(), String> {
        let source = match coordinate {
            0 => &mut self.x_source,
            1 => &mut self.y_source,
            2 => &mut self.z_source,
            _ => return Err("invalid stem coordinate".into()),
        };
        if source
            .as_ref()
            .is_none_or(|old| old.shape() != data.shape())
        {
            return Err("stem data must match the existing grid shape".into());
        }
        let values = data.materialize_f64();
        *source = Some(data);
        match coordinate {
            0 => self.x = values,
            1 => self.y = values,
            _ => self.z = values,
        }
        self.invalidate_geometry();
        Ok(())
    }

    pub fn invalidate_geometry(&mut self) {
        self.bounds = None;
        self.dirty = true;
        self.marker_dirty = true;
    }

    fn endpoints(&self, i: usize) -> Option<(Vec3, Vec3)> {
        let x = self.x[i] as f32;
        let y = self.y[i] as f32;
        let b = self.baseline as f32;
        let (start, end) = match self.z.get(i) {
            Some(&z) => (Vec3::new(x, y, b), Vec3::new(x, y, z as f32)),
            None => (Vec3::new(x, b, 0.), Vec3::new(x, y, 0.)),
        };
        (start.is_finite() && end.is_finite()).then_some((start, end))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_gpu_buffer(
        color: Vec4,
        line_width: f32,
        line_style: LineStyle,
        baseline: f64,
        baseline_color: Vec4,
        baseline_visible: bool,
        buffer: GpuVertexBuffer,
        vertex_count: usize,
        bounds: BoundingBox,
    ) -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            x_source: None,
            y_source: None,
            z: Vec::new(),
            z_source: None,
            baseline,
            color,
            line_width,
            line_style,
            baseline_color,
            baseline_visible,
            marker: None,
            label: None,
            visible: true,
            vertices: None,
            bounds: None,
            dirty: false,
            gpu_vertices: Some(buffer),
            gpu_vertex_count: Some(vertex_count),
            gpu_bounds: Some(bounds),
            gpu_inputs: None,
            marker_vertices: None,
            marker_gpu_vertices: None,
            marker_dirty: true,
        }
    }

    pub fn with_style(
        mut self,
        color: Vec4,
        line_width: f32,
        line_style: LineStyle,
        baseline: f64,
    ) -> Self {
        self.color = color;
        self.line_width = line_width.max(0.5);
        self.line_style = line_style;
        self.baseline = baseline;
        self.dirty = true;
        self.marker_dirty = true;
        self.gpu_vertices = None;
        self.gpu_vertex_count = None;
        self.gpu_bounds = None;
        self.marker_gpu_vertices = None;
        self
    }

    pub fn with_gpu_source_inputs(mut self, inputs: StemGpuInputs) -> Self {
        self.gpu_inputs = Some(inputs);
        self
    }

    pub fn with_baseline_style(mut self, color: Vec4, visible: bool) -> Self {
        self.baseline_color = color;
        self.baseline_visible = visible;
        self.dirty = true;
        self
    }

    pub fn with_label<S: Into<String>>(mut self, label: S) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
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

    pub fn generate_vertices(&mut self) -> &Vec<Vertex> {
        if self.gpu_vertices.is_some() {
            if self.vertices.is_none() {
                self.vertices = Some(Vec::new());
            }
            return self.vertices.as_ref().unwrap();
        }
        if self.dirty || self.vertices.is_none() {
            let mut vertices = Vec::new();
            let finite_x: Vec<f32> = self
                .x
                .iter()
                .map(|v| *v as f32)
                .filter(|v| v.is_finite())
                .collect();
            if self.z_source.is_none() && self.baseline_visible && !finite_x.is_empty() {
                let min_x = finite_x.iter().copied().fold(f32::INFINITY, f32::min);
                let max_x = finite_x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                vertices.push(Vertex::new(
                    Vec3::new(min_x, self.baseline as f32, 0.0),
                    self.baseline_color,
                ));
                vertices.push(Vertex::new(
                    Vec3::new(max_x, self.baseline as f32, 0.0),
                    self.baseline_color,
                ));
            }
            for i in 0..self.x.len() {
                let Some((start, end)) = self.endpoints(i) else {
                    continue;
                };
                if self.z_source.is_some()
                    && matches!(
                        self.line_style,
                        LineStyle::Dashed | LineStyle::DashDot | LineStyle::Dotted
                    )
                {
                    // Subdivide each stem so a dash pattern never skips whole samples.
                    let steps = 17;
                    for k in 0..steps {
                        if include_segment(k, self.line_style) {
                            vertices.push(Vertex::new(
                                start.lerp(end, k as f32 / steps as f32),
                                self.color,
                            ));
                            vertices.push(Vertex::new(
                                start.lerp(end, (k + 1) as f32 / steps as f32),
                                self.color,
                            ));
                        }
                    }
                } else if include_segment(i, self.line_style) {
                    vertices.push(Vertex::new(start, self.color));
                    vertices.push(Vertex::new(end, self.color));
                }
            }
            self.vertices = Some(vertices);
            self.dirty = false;
        }
        self.vertices.as_ref().unwrap()
    }

    pub fn marker_render_data(&mut self) -> Option<RenderData> {
        let marker = self.marker.clone()?;
        if let Some(gpu_vertices) = self.marker_gpu_vertices.clone() {
            let vertex_count = gpu_vertices.vertex_count;
            if vertex_count == 0 {
                return None;
            }
            return Some(RenderData {
                pipeline_type: PipelineType::Points,
                vertices: Vec::new(),
                indices: None,
                gpu_vertices: Some(gpu_vertices),
                bounds: None,
                material: Material {
                    albedo: marker.face_color,
                    emissive: marker.edge_color,
                    roughness: 1.0,
                    metallic: marker_shape_code(marker.kind) as f32,
                    alpha_mode: if marker.face_color.w < 0.999 {
                        AlphaMode::Blend
                    } else {
                        AlphaMode::Opaque
                    },
                    ..Default::default()
                },
                draw_calls: vec![DrawCall {
                    vertex_offset: 0,
                    vertex_count,
                    index_offset: None,
                    index_count: None,
                    instance_count: 1,
                }],
                image: None,
            });
        }
        if self.marker_dirty || self.marker_vertices.is_none() {
            let mut vertices = Vec::new();
            for i in 0..self.x.len() {
                let Some((_, tip)) = self.endpoints(i) else {
                    continue;
                };
                vertices.push(Vertex {
                    position: tip.to_array(),
                    color: marker.face_color.to_array(),
                    normal: [0.0, 0.0, marker.size],
                    tex_coords: [0.0, 0.0],
                });
            }
            self.marker_vertices = Some(vertices);
            self.marker_dirty = false;
        }
        let vertices = self.marker_vertices.as_ref()?;
        if vertices.is_empty() {
            return None;
        }
        Some(RenderData {
            pipeline_type: if self.z_source.is_some() {
                PipelineType::Scatter3
            } else {
                PipelineType::Points
            },
            vertices: vertices.clone(),
            indices: None,
            gpu_vertices: None,
            bounds: None,
            material: Material {
                albedo: marker.face_color,
                emissive: marker.edge_color,
                roughness: 1.0,
                metallic: marker_shape_code(marker.kind) as f32,
                alpha_mode: if marker.face_color.w < 0.999 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                ..Default::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count: vertices.len(),
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            image: None,
        })
    }

    pub fn bounds(&mut self) -> BoundingBox {
        if let Some(bounds) = self.gpu_bounds {
            return bounds;
        }
        if self.dirty || self.bounds.is_none() {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for i in 0..self.x.len() {
                if let Some((start, end)) = self.endpoints(i) {
                    min = min.min(start).min(end);
                    max = max.max(start).max(end);
                }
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
        let bounds = self.bounds();
        let (vertices, vertex_count, gpu_vertices) = if self.gpu_vertices.is_some() {
            (
                Vec::new(),
                self.gpu_vertex_count.unwrap_or(0),
                self.gpu_vertices.clone(),
            )
        } else {
            let vertices = self.generate_vertices().clone();
            let count = vertices.len();
            (vertices, count, None)
        };
        RenderData {
            pipeline_type: PipelineType::Lines,
            vertices,
            indices: None,
            gpu_vertices,
            bounds: Some(bounds),
            material: Material {
                albedo: self.color,
                roughness: self.line_width,
                ..Default::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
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
        if self.z_source.is_some() {
            use crate::geometry::stroke3d::{tessellate_polyline_tube, StrokeCap3D, StrokeStyle3D};
            let mut render = self.render_data();
            if let Some(vp) = viewport_px.filter(|_| thick) {
                let radius = crate::core::data_units_per_px_3d_camera(&bounds, vp, None)
                    * self.line_width
                    * 0.5;
                let mut points = Vec::with_capacity(render.vertices.len() / 2 * 3);
                for pair in render.vertices.chunks_exact(2) {
                    points.extend([
                        Vec3::from_array(pair[0].position),
                        Vec3::from_array(pair[1].position),
                        Vec3::NAN,
                    ]);
                }
                render.vertices = tessellate_polyline_tube(
                    &points,
                    self.color,
                    StrokeStyle3D::new(radius, LineStyle::Solid, StrokeCap3D::Butt),
                    8,
                );
                render.pipeline_type = PipelineType::Triangles;
                render.draw_calls[0].vertex_count = render.vertices.len();
            }
            return render;
        }
        let (vertices, pipeline_type) = match viewport_px {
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
                // A baseline at or below zero on a log axis starts stems at the axes edge.
                let segments = stroke::pixel_segments_from_pairs(&map, &pairs, true);
                stroke::segment_geometry(&map, &segments, self.line_width.max(0.1))
            }
            None if thick => return self.render_data(),
            _ => (self.generate_vertices().clone(), PipelineType::Lines),
        };
        let vertex_count = vertices.len();
        RenderData {
            pipeline_type,
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: Some(bounds),
            material: Material {
                albedo: self.color,
                roughness: self.line_width.max(0.0),
                ..Default::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            image: None,
        }
    }

    pub fn estimated_memory_usage(&self) -> usize {
        self.z.len() * std::mem::size_of::<f64>()
            + self
                .z_source
                .as_ref()
                .map_or(0, NumericPlotData::estimated_byte_len)
            + self
                .vertices
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
            + self
                .marker_vertices
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = self.label.as_ref().map_or(0, String::capacity);
        for values in [&self.x, &self.y, &self.z] {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::vec::<f64>(values.capacity())?,
            )?;
        }
        for source in [&self.x_source, &self.y_source, &self.z_source]
            .into_iter()
            .flatten()
        {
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

fn include_segment(index: usize, style: LineStyle) -> bool {
    match style {
        LineStyle::None => false,
        LineStyle::Solid => true,
        LineStyle::Dashed => (index % 4) < 2,
        LineStyle::Dotted => index.is_multiple_of(4),
        LineStyle::DashDot => {
            let m = index % 6;
            m < 2 || m == 3
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stem_bounds_include_baseline() {
        let mut plot = StemPlot::new(vec![0.0, 1.0], vec![1.0, -2.0])
            .unwrap()
            .with_style(Vec4::ONE, 1.0, LineStyle::Solid, -1.0);
        let bounds = plot.bounds();
        assert_eq!(bounds.min.y, -2.0);
        assert_eq!(bounds.max.y, 1.0);
    }

    #[test]
    fn thick_stem_use_viewport_aware_triangles() {
        let mut plot = StemPlot::new(vec![0.0, 1.0], vec![1.0, 2.0])
            .unwrap()
            .with_style(Vec4::ONE, 2.0, LineStyle::Solid, 0.0);
        let render = plot.render_data_with_viewport(Some((600, 400)));
        assert_eq!(render.pipeline_type, PipelineType::Triangles);
        assert!(!render.vertices.is_empty());
    }
}
